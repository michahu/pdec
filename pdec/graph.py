from __future__ import annotations

import re
from collections import defaultdict

import torch
import torch.nn as nn

PARTS = ("rot", "pass")


def head_node(layer, head):
    return f"attn_output-{layer}-{head}"


def path_node(layer, head, src):
    return f"attn_output-{layer}-{head}-{src}"


def mlp_node(layer):
    return f"mlp-{layer}"


_HOP = re.compile(r"^attn_output-(\d+)-(\d+)-(.+)$")


def parse_path(name: str):
    hops = []
    while True:
        m = _HOP.match(name)
        if not m:
            return hops, name
        hops.append((int(m.group(1)), int(m.group(2))))
        name = m.group(3)


def layer_keys(config):
    return sorted(k for k in config if k != "lm_head")


def is_linear_layer(layer_cfg):
    return layer_cfg.get("layer_type") == "linear_attention"


def full_config_stage1(num_layers, num_heads, parallel=True, has_gate=False, layer_types=None):
    def upstream(layer):
        return ["wte"] + [head_node(l, h) for l in range(layer) for h in range(num_heads)] + [mlp_node(l) for l in range(layer)]

    def mlp_upstream(layer):
        return upstream(layer) + ([] if parallel else [head_node(layer, h) for h in range(num_heads)])

    hybrid = layer_types is not None and any(t == "linear_attention" for t in layer_types)
    config = {}
    for layer in range(num_layers):
        lt = layer_types[layer] if layer_types is not None else "full_attention"
        acts = ("q", "k", "v", "g") if (has_gate or lt == "linear_attention") else ("q", "k", "v")
        entry = {act: {h: upstream(layer) for h in range(num_heads)} for act in acts} | {"mlp": mlp_upstream(layer)}
        if hybrid:
            entry["layer_type"] = lt
        config[layer] = entry
    config["lm_head"] = upstream(num_layers)
    return config


def to_stage2(config1, num_layers, num_heads):
    used = {src for src in iter_sources(config1)}
    config = {}

    def expand(srcs, layer_limit):
        out = []
        for s in srcs:
            m = re.match(r"^attn_output-(\d+)-(\d+)$", s)
            if m:
                l, h = int(m.group(1)), int(m.group(2))
                assert l < layer_limit
                if is_linear_layer(config1[l]):
                    out.append(s)
                else:
                    out += [path_node(l, h, p) for p in config[l]["v"][h]]
            else:
                out.append(s)
        return out

    for layer in range(num_layers):
        c1 = config1[layer]
        opt_acts = ("q", "k", "g") if "g" in c1 else ("q", "k")
        if is_linear_layer(c1):
            entry = {act: {h: expand(c1[act][h], layer) if head_node(layer, h) in used else []
                           for h in range(num_heads)} for act in ("q", "k", "v") + (("g",) if "g" in c1 else ())}
        else:
            entry = {act: {h: expand(c1[act][h], layer) if head_node(layer, h) in used else []
                           for h in range(num_heads)} for act in opt_acts}
            entry["v"] = {
                h: (expand(c1["v"][h], layer) + ["bias"]) if head_node(layer, h) in used else []
                for h in range(num_heads)
            }
        config[layer] = entry
        entry["mlp"] = expand(c1["mlp"], layer + 1)
        if "layer_type" in c1:
            entry["layer_type"] = c1["layer_type"]
    config["lm_head"] = expand(config1["lm_head"], num_layers)
    return config


def count_stage2_edges(config1, num_layers, num_heads):
    used = set(iter_sources(config1))
    n_paths = {}

    def paths(s):
        m = re.match(r"^attn_output-(\d+)-(\d+)$", s)
        return n_paths[(int(m.group(1)), int(m.group(2)))] if m else 1

    n = 0
    for layer in range(num_layers):
        c1 = config1[layer]
        opt_acts = ("q", "k", "g") if "g" in c1 else ("q", "k")
        lin = is_linear_layer(c1)
        for h in range(num_heads):
            if head_node(layer, h) not in used:
                n_paths[(layer, h)] = 0
                continue
            v = sum(paths(s) for s in c1["v"][h])
            n_paths[(layer, h)] = 1 if lin else v + 1
            n += v + sum(paths(s) for a in opt_acts for s in c1[a][h])
        n += sum(paths(s) for s in c1["mlp"])
    return n + sum(paths(s) for s in config1["lm_head"])


def to_stage3(config2, num_layers, num_heads, parts=PARTS):
    config = {}
    for layer in range(num_layers):
        c2 = config2[layer]
        entry = {
            "q": {h: list(c2["q"][h]) for h in range(num_heads)},
            "k": {h: list(c2["k"][h]) for h in range(num_heads)},
            "v": {h: list(c2["v"][h]) for h in range(num_heads)},
            "mlp": list(c2["mlp"]),
            "qk": {},
        }
        if "g" in c2:
            entry["g"] = {h: list(c2["g"][h]) for h in range(num_heads)}
        if "layer_type" in c2:
            entry["layer_type"] = c2["layer_type"]
        lin = is_linear_layer(c2)
        for h in range(num_heads):
            if lin or not c2["v"][h]:
                entry["qk"][h] = []
            else:
                qs, ks = entry["q"][h], entry["k"][h]
                entry["qk"][h] = [[qi, ki, part] for qi in qs + ["bias"] for ki in ks + ["bias"] for part in parts]
        config[layer] = entry
    config["lm_head"] = list(config2["lm_head"])
    return config


def iter_sources(config):
    for layer in layer_keys(config):
        c = config[layer]
        for act in ("q", "k", "v", "g"):
            for h in c.get(act, {}):
                yield from c[act][h]
        yield from c["mlp"]
        for h in c.get("qk", {}):
            for qi, ki, _ in c["qk"][h]:
                yield qi
                yield ki
    yield from config["lm_head"]


def cleanup_stage3(config, num_heads, logger=print):
    while True:
        changed = False
        for layer in layer_keys(config):
            c = config[layer]
            if is_linear_layer(c):
                continue
            for h in range(num_heads):
                c["q"][h] = sorted({t[0] for t in c["qk"][h] if t[0] != "bias"}, key=_src_order)
                c["k"][h] = sorted({t[1] for t in c["qk"][h] if t[1] != "bias"}, key=_src_order)
        needed = set()
        for layer in layer_keys(config):
            c = config[layer]
            for h in range(num_heads):
                if c["v"][h]:
                    needed.update(c["q"][h])
                    needed.update(c["k"][h])
                    needed.update(p for p in c["v"][h] if p != "bias")
                    if "g" in c:
                        needed.update(c["g"][h])
            needed.update(c["mlp"])
        needed.update(config["lm_head"])
        for layer in layer_keys(config):
            c = config[layer]
            lin = is_linear_layer(c)
            for h in range(num_heads):
                if lin:
                    if c["v"][h] and head_node(layer, h) not in needed:
                        logger(head_node(layer, h), "is removed")
                        for a in ("q", "k", "v") + (("g",) if "g" in c else ()):
                            c[a][h] = []
                        changed = True
                else:
                    keep = [p for p in c["v"][h] if path_node(layer, h, p) in needed]
                    if keep != c["v"][h]:
                        for p in set(c["v"][h]) - set(keep):
                            logger(path_node(layer, h, p), "is removed")
                        c["v"][h] = keep
                        changed = True
                    if not c["v"][h]:
                        if c["qk"][h]:
                            c["qk"][h] = []
                            changed = True
                        if "g" in c and c["g"][h]:
                            c["g"][h] = []
                            changed = True
            if c["mlp"] and mlp_node(layer) not in needed:
                logger(mlp_node(layer), "is removed")
                c["mlp"] = []
                changed = True
        if not changed:
            return config


def _src_order(name):
    hops, origin = parse_path(name)
    return (len(hops), hops, origin)


def count_edges(config, stage):
    if stage == 3:
        return sum(len(config[l]["qk"][h]) for l in layer_keys(config) for h in config[l]["qk"])
    n = len(config["lm_head"])
    for l in layer_keys(config):
        c = config[l]
        opt_acts = ("q", "k", "g") if "g" in c else ("q", "k")
        n += len(c["mlp"]) + sum(len(c[a][h]) for a in opt_acts for h in c[a])
        n += sum(len([p for p in c["v"][h] if p != "bias"]) for h in c["v"])
    return n


def config_to_json(config):
    return {str(k): (v if k == "lm_head" else {a: ({str(h): x for h, x in d.items()} if isinstance(d, dict) else d)
                                               for a, d in v.items()})
            for k, v in config.items()}


def config_from_json(obj):
    out = {}
    for k, v in obj.items():
        if k == "lm_head":
            out[k] = list(v)
        else:
            out[int(k)] = {a: ({int(h): x for h, x in d.items()} if isinstance(d, dict)
                               else (d if isinstance(d, str) else list(d)))
                           for a, d in v.items()}
    return out


class EdgeGraph:

    def __init__(self, num_nodes, node_names, edge_src, required, optional, sink):
        self.node_names = node_names
        self.edge_src = torch.tensor(edge_src, dtype=torch.long)
        self.required = required
        self.optional = optional
        self.sink = sink
        n_edges = len(edge_src)
        out = defaultdict(list)
        for e, s in enumerate(edge_src):
            out[s].append(e)
        self.out_edges = {n: torch.tensor(v, dtype=torch.long) for n, v in out.items()}
        self.num_nodes = num_nodes
        self.n_edges = n_edges
        self._dev = None

    def to(self, device):
        if self._dev != device:
            self.edge_src = self.edge_src.to(device)
            self.required = {n: [g.to(device) for g in gs] for n, gs in self.required.items()}
            self.optional = {n: g.to(device) for n, g in self.optional.items()}
            self.out_edges = {n: g.to(device) for n, g in self.out_edges.items()}
            self._dev = device
        return self

    def _incoming(self, n):
        gs = list(self.required.get(n, []))
        if n in self.optional and self.optional[n].numel():
            gs.append(self.optional[n])
        return gs

    @torch.no_grad()
    def keep_mask(self, on: torch.Tensor):
        self.to(on.device)
        B = on.size(0)
        R = torch.zeros(B, self.num_nodes, dtype=torch.bool, device=on.device)
        for n in range(self.num_nodes):
            groups = self.required.get(n)
            if groups is None:
                R[:, n] = True
                continue
            ok = torch.ones(B, dtype=torch.bool, device=on.device)
            for g in groups:
                ok &= (on[:, g] & R[:, self.edge_src[g]]).any(1)
            R[:, n] = ok
        dst_alive = torch.zeros_like(on)
        for n in range(self.num_nodes):
            for g in self._incoming(n):
                dst_alive[:, g] |= R[:, n:n + 1]
        on = on & R[:, self.edge_src] & dst_alive

        Rout = torch.zeros_like(R)
        dst_alive = torch.zeros_like(on)
        for n in range(self.num_nodes - 1, -1, -1):
            if n == self.sink:
                Rout[:, n] = True
            elif n in self.out_edges:
                oe = self.out_edges[n]
                Rout[:, n] = (on[:, oe] & dst_alive[:, oe]).any(1)
            for g in self._incoming(n):
                dst_alive[:, g] |= Rout[:, n:n + 1]
        return on & Rout[:, self.edge_src] & dst_alive


def build_edge_graph(config, stage, param_index, num_heads):
    names = ["wte"]
    node_id = {"wte": 0}
    required, optional = {}, {}
    edge_src = [None] * len(param_index)

    def add_node(name):
        node_id[name] = len(names)
        names.append(name)
        return node_id[name]

    def edges_of(keys):
        idx = [param_index[k] for k in keys]
        for k, i in zip(keys, idx):
            edge_src[i] = k[-1]
        return torch.tensor(idx, dtype=torch.long)

    for layer in layer_keys(config):
        c = config[layer]
        opt_acts = ("q", "k", "g") if "g" in c else ("q", "k")
        lin = is_linear_layer(c)
        for h in range(num_heads):
            qkg = edges_of([(layer, a, h, s) for a in opt_acts for s in c[a][h]])
            if stage == 1 or lin:
                if not c["v"][h]:
                    continue
                n = add_node(head_node(layer, h))
                required[n] = [edges_of([(layer, "v", h, s) for s in c["v"][h]])]
                optional[n] = qkg
            else:
                path_nodes = []
                for p in c["v"][h]:
                    n = add_node(path_node(layer, h, p))
                    required[n] = [] if p == "bias" else [edges_of([(layer, "v", h, p)])]
                    path_nodes.append(n)
                for n in path_nodes:
                    optional[n] = qkg
        if c["mlp"]:
            n = add_node(mlp_node(layer))
            required[n] = [edges_of([(layer, "mlp", s) for s in c["mlp"]])]
    sink = add_node("lm_head")
    required[sink] = [edges_of([("lm_head", s) for s in config["lm_head"]])]
    missing = [s for s in edge_src if s is not None and s not in node_id]
    assert not missing, f"edge sources without a node: {missing[:5]}"
    assert all(s is not None for s in edge_src), "some params are not edges of the graph"
    return EdgeGraph(len(names), names, [node_id[s] for s in edge_src], required, optional, sink)


class EdgeSampler(nn.Module):

    def __init__(self, num_params, graph: EdgeGraph | None = None, init=10.0, weights=None):
        super().__init__()
        self.sample_params = nn.Parameter(torch.ones(num_params) * init)
        self.graph = graph
        self.register_buffer("weights", torch.ones(num_params) if weights is None else weights.float())

    def _prune(self, masks):
        if self.graph is None:
            return masks
        return masks * self.graph.keep_mask(masks > 0)

    def sample_masks(self, bz):
        prob = torch.sigmoid(self.sample_params).unsqueeze(0).expand(bz, -1)
        unif = torch.rand_like(prob)
        window = (prob * (1 - prob)).detach().clamp_min(1e-6)
        prob = window * prob + (1 - window) * prob.detach()
        masks = ((prob - unif) / window + 0.5).clamp(0, 1)
        masks = self._prune(masks)
        n_samples = ((masks < 1 - 1e-3) & (masks > 1e-3)).sum(0).float()
        grad_wts = torch.where(n_samples < 1, 0, bz / n_samples)
        return grad_wts * masks + (1 - grad_wts) * masks.detach()

    def sample_binary_masks(self, bz, threshold=0.0):
        masks = (self.sample_params > threshold).float().unsqueeze(0).expand(bz, -1)
        return self._prune(masks)

    def penalty(self):
        return (torch.sigmoid(self.sample_params) * self.weights).sum()

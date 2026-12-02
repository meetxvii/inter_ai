"use client";

import { useCallback, useMemo, useState } from "react";
import { Note, PlaygroundFrame, PlaygroundLayout, Select, Slider, Stat, Stats } from "@/components/viz/Controls";
import { DecisionBoundary } from "@/components/viz/DecisionBoundary";
import { PlayerControls } from "@/components/viz/PlayerControls";
import { DATASETS_2D, type Dataset2D } from "@/lib/datasets/classification2d";
import { useStepper } from "@/lib/engine/useStepper";
import { leafCount, predictTree, splitSegments } from "@/lib/ml/tree";
import { DEFAULTS, type Params, accuracy, algo } from "./algo";
import { TreeDiagram } from "./TreeDiagram";

export default function Playground() {
  const [params, setParams] = useState<Params>(DEFAULTS);
  const set = <K extends keyof Params>(key: K) => (value: Params[K]) => setParams((p) => ({ ...p, [key]: value }));
  const run = useStepper(algo, params, { initialSpeed: 4 });
  const s = run.state;
  const { tree } = s;
  const predict = useCallback((x: number, y: number) => predictTree(tree, x, y), [tree]);
  const segments = useMemo(() => splitSegments(tree, [-1.5, 1.5, -1.5, 1.5]), [tree]);
  const depth = Math.max(...tree.nodes.map((n) => n.depth));

  return (
    <PlaygroundFrame>
      <PlaygroundLayout
        settings={
          <>
            <Select label="Dataset" value={params.dataset} options={Object.keys(DATASETS_2D) as Dataset2D[]} onChange={set("dataset")} format={(d) => DATASETS_2D[d]} />
            <Slider label="Noise" value={params.noise} min={0} max={0.4} step={0.02} onChange={set("noise")} format={(v) => v.toFixed(2)} />
            <Slider label="Max depth" value={params.maxDepth} min={1} max={10} step={1} onChange={set("maxDepth")} />
            <Select label="Min samples per leaf" value={params.minLeaf} options={[1, 3, 10, 25]} onChange={set("minLeaf")} />
            <Select label="Impurity" value={params.criterion} options={["gini", "entropy"] as const} onChange={set("criterion")} format={(c) => (c === "gini" ? "Gini" : "Entropy")} />
            <p className="col-span-2 text-xs leading-snug text-ink-faint lg:col-span-1">Changing a setting regrows the tree from the root.</p>
          </>
        }
        main={
          <>
            <DecisionBoundary
              predict={predict}
              points={s.train}
              resolution={90}
              overlay={segments.map((g) => (
                <line
                  key={g.id}
                  x1={g.x0}
                  y1={g.y0}
                  x2={g.x1}
                  y2={g.y1}
                  stroke="var(--ink)"
                  strokeWidth={g.id === s.lastSplit ? 3.5 : 1.25}
                  vectorEffect="non-scaling-stroke"
                />
              ))}
              label={`Decision tree with ${leafCount(tree)} leaves`}
            />
            <Note>Each ink line is one question; the thick one is the newest. Shading is each leaf’s share of class 1.</Note>
          </>
        }
        side={
          <>
            <div>
              <TreeDiagram tree={tree} highlight={s.lastSplit} />
              <Note>Leaves show their share of class 1; hover a node for its size. The ringed node is the newest split.</Note>
            </div>
            <Stats>
              <Stat label="Depth, leaves" value={`${depth}, ${leafCount(tree)}`} />
              <Stat label="Train accuracy" value={`${(accuracy(tree, s.train) * 100).toFixed(0)}%`} />
              <Stat label="Test accuracy" value={`${(accuracy(tree, s.test) * 100).toFixed(0)}%`} />
            </Stats>
            {run.done && <Note>Fully grown: every leaf is pure, at max depth, or too small to split.</Note>}
          </>
        }
        transport={<PlayerControls run={run} stepLabel="Split" />}
      />
    </PlaygroundFrame>
  );
}

import type { Heading, Root } from 'mdast';

type Node = { type: string; children?: Node[] };

function collect(node: Node, out: Heading[]): Heading[] {
  if (node.type === 'heading') out.push(node as Heading);
  for (const child of node.children ?? []) collect(child, out);
  return out;
}

/**
 * The post page renders the title as the only <h1>. Posts that use `#` for their sections
 * get every heading shifted down one level, so the sections become <h2> and the outline stays intact.
 */
export function remarkDemoteHeadings() {
  return (tree: Root) => {
    const headings = collect(tree as Node, []);
    if (!headings.some((h) => h.depth === 1)) return;
    for (const h of headings) h.depth = Math.min(h.depth + 1, 6) as Heading['depth'];
  };
}

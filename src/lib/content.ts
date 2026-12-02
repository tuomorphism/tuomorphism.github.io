import { getCollection, type CollectionEntry } from 'astro:content';

export type Project = CollectionEntry<'projects'>;
export type Post = CollectionEntry<'posts'>;

export const postUrl = (post: Post) => `/blog/${post.id}`;
export const seriesUrl = (project: Project) => `/blog/${project.id}`;

/** Featured first, then most recent, then by title. */
export async function getProjects(): Promise<Project[]> {
  const projects = await getCollection('projects');
  return projects.sort(
    (a, b) =>
      Number(b.data.featured) - Number(a.data.featured) ||
      b.data.date.valueOf() - a.data.date.valueOf() ||
      a.data.title.localeCompare(b.data.title)
  );
}

/** Published posts (drafts only in dev), newest first. */
export async function getPosts(): Promise<Post[]> {
  const posts = await getCollection('posts', ({ data }) => import.meta.env.DEV || !data.draft);
  return posts.sort(
    (a, b) => b.data.publishDate.valueOf() - a.data.publishDate.valueOf() || a.data.title.localeCompare(b.data.title)
  );
}

/** A project's posts in reading order. */
export function seriesOf(projectId: string, posts: Post[]): Post[] {
  return posts
    .filter((p) => p.data.project?.id === projectId)
    .sort(
      (a, b) =>
        (a.data.order ?? Infinity) - (b.data.order ?? Infinity) ||
        a.data.publishDate.valueOf() - b.data.publishDate.valueOf()
    );
}

/** A series project with its posts, in reading order. */
export interface Series {
  project: Project;
  posts: Post[];
  latest: Post;
}

/** Series projects that have at least one published post. */
export function getSeries(projects: Project[], posts: Post[]): Series[] {
  return projects
    .filter((p) => p.data.series)
    .map((project) => {
      const parts = seriesOf(project.id, posts);
      const latest = parts.reduce<Post | undefined>(
        (a, b) => (!a || b.data.publishDate > a.data.publishDate ? b : a),
        undefined
      );
      return latest && { project, posts: parts, latest };
    })
    .filter((s): s is Series => Boolean(s));
}

export type WritingEntry = { kind: 'post'; post: Post; date: Date } | { kind: 'series'; series: Series; date: Date };

/** The blog list: standalone posts, plus one entry per series dated by its latest part. Newest first. */
export function writingEntries(posts: Post[], projects: Project[]): WritingEntry[] {
  const series = getSeries(projects, posts);
  const inSeries = new Set(series.map((s) => s.project.id));
  const entries: WritingEntry[] = [
    ...posts
      .filter((p) => !(p.data.project && inSeries.has(p.data.project.id)))
      .map((post) => ({ kind: 'post' as const, post, date: post.data.publishDate })),
    ...series.map((s) => ({ kind: 'series' as const, series: s, date: s.latest.data.publishDate })),
  ];
  return entries.sort((a, b) => b.date.valueOf() - a.date.valueOf());
}

export function neighbours(post: Post, posts: Post[]): { prev?: Post; next?: Post } {
  if (!post.data.project) return {};
  const series = seriesOf(post.data.project.id, posts);
  const i = series.findIndex((p) => p.id === post.id);
  return { prev: series[i - 1], next: series[i + 1] };
}

export const isVideo = (url: string) => /\.(mp4|webm)$/i.test(url);

export const formatDate = (d: Date) =>
  d.toLocaleDateString('en-GB', { year: 'numeric', month: 'short', day: 'numeric', timeZone: 'UTC' });

/** The page's public path: with `build.format: 'file'` Astro reports `/about.html` and `/index.html` during builds. */
export const pagePath = (url: URL) => url.pathname.replace(/(\/index)?\.html$/, '').replace(/\/$/, '') || '/';

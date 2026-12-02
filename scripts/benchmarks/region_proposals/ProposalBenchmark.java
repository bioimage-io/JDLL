import java.io.*;
import java.lang.management.*;
import java.nio.file.*;
import java.util.*;

/** Standalone 2D experiment. Coordinates and extents are in training pixels. */
public class ProposalBenchmark {
    static final int PATCH = 256, PLACEMENT_RADIUS = 32, STRIDE = 308, BIN = 154;
    static final boolean HALF_DIAMETER = Boolean.getBoolean("jdll.halfDiameter");
    static final int R = HALF_DIAMETER ? PLACEMENT_RADIUS / 2 : PLACEMENT_RADIUS;
    static final String[] METHODS = {"F", "A", "B", "C", "D", "E", "K", "H"};
    record Point(int x, int y) {}
    record Disk(int x, int y, boolean scattered) {}
    record Field(String family, int width, int seed, List<Disk> disks, List<Point> witnesses) {}
    record Region(int x, int y, int side) {
        boolean overlaps(Region b) {
            return x < b.x + b.side && b.x < x + side && y < b.y + b.side && b.y < y + side;
        }
        boolean touchesDiskBounds(int cx, int cy) {
            return cx + PLACEMENT_RADIUS > x && cy + PLACEMENT_RADIUS > y &&
                   cx - PLACEMENT_RADIUS < x + side && cy - PLACEMENT_RADIUS < y + side;
        }
    }
    static int clamp(int x, int hi) { return Math.max(0, Math.min(x, hi)); }
    static int sq(int x) { return x * x; }
    static boolean conflicts(Point a, Point b) {
        return Math.abs(a.x - b.x) < STRIDE && Math.abs(a.y - b.y) < STRIDE;
    }
    static boolean complete(Disk d, Point p) {
        return complete(d, p, R);
    }
    static boolean complete(Disk d, Point p, int radius) {
        return d.x - radius >= p.x && d.y - radius >= p.y &&
               d.x + radius <= p.x + PATCH && d.y + radius <= p.y + PATCH;
    }
    static boolean intersects(Disk d, Point p) {
        int dx = Math.max(0, Math.max(p.x - d.x, d.x - p.x - PATCH));
        int dy = Math.max(0, Math.max(p.y - d.y, d.y - p.y - PATCH));
        return sq(dx) + sq(dy) < R * R;
    }
    static class Index {
        final int columns;
        final ArrayList<Integer>[] cells;
        @SuppressWarnings("unchecked")
        Index(int width, int bin) {
            columns = (width + bin - 1) / bin;
            cells = (ArrayList<Integer>[]) new ArrayList<?>[columns * columns];
        }
        void add(int xBin, int yBin, int id) {
            int k = yBin * columns + xBin;
            if (cells[k] == null) cells[k] = new ArrayList<>();
            cells[k].add(id);
        }
    }
    static void randomDisks(int count, int width, Random rng, List<Region> regions, List<Disk> disks) {
        int spacing = 2 * PLACEMENT_RADIUS;
        Index index = new Index(width, spacing);
        for (int i = 0; i < disks.size(); i++) {
            Disk d = disks.get(i);
            index.add(d.x / spacing, d.y / spacing, i);
        }
        for (int added = 0, tries = 0; added < count; tries++) {
            if (tries > 2_000_000) throw new IllegalStateException("Could not place disks");
            int x = PLACEMENT_RADIUS + rng.nextInt(width - spacing + 1);
            int y = PLACEMENT_RADIUS + rng.nextInt(width - spacing + 1);
            boolean ok = true;
            for (Region a : regions) if (a.touchesDiskBounds(x, y)) { ok = false; break; }
            int bx = x / spacing, by = y / spacing;
            for (int j = Math.max(0, by - 1); ok && j <= Math.min(index.columns - 1, by + 1); j++)
                for (int i = Math.max(0, bx - 1); ok && i <= Math.min(index.columns - 1, bx + 1); i++) {
                    var near = index.cells[j * index.columns + i];
                    if (near != null) for (int id : near) {
                        Disk d = disks.get(id);
                        if (sq(d.x - x) + sq(d.y - y) < sq(spacing)) { ok = false; break; }
                    }
                }
            if (ok) { index.add(bx, by, disks.size()); disks.add(new Disk(x, y, true)); added++; }
        }
    }
    static Field clustered(int width, int side, int seed) {
        Random rng = new Random(900_001L * seed + 401L * width + side);
        List<Region> regions = new ArrayList<>();
        List<Disk> disks = new ArrayList<>();
        int primary = side == 512 ? 10 : 30;
        for (int i = 0; i < primary + 3 + seed % 2; i++) {
            int s = i < primary ? side : 232;
            Region a;
            do { a = new Region(rng.nextInt(width - s + 1), rng.nextInt(width - s + 1), s); }
            while (regions.stream().anyMatch(a::overlaps));
            regions.add(a);
            List<Point> slots = new ArrayList<>();
            if (s == 232) {
                for (int row = 0; row < 4; row++)
                    for (int col = 0; col < 3; col++)
                        slots.add(new Point(PLACEMENT_RADIUS + 64 * col + 32 * (row % 2), PLACEMENT_RADIUS + 56 * row));
            } else {
                for (int y = PLACEMENT_RADIUS; y <= s - PLACEMENT_RADIUS; y += 2 * PLACEMENT_RADIUS)
                    for (int x = PLACEMENT_RADIUS; x <= s - PLACEMENT_RADIUS; x += 2 * PLACEMENT_RADIUS)
                        slots.add(new Point(x, y));
            }
            Collections.shuffle(slots, rng);
            int count = s == 232 ? 10 : s == 512 ? 56 : 14;
            for (Point p : slots.subList(0, count)) disks.add(new Disk(a.x + p.x, a.y + p.y, false));
        }
        randomDisks(100, width, rng, regions, disks);
        return new Field("regions" + side, width, seed, disks, List.of());
    }
    static Field uniform(int seed) {
        List<Disk> disks = new ArrayList<>();
        randomDisks(2000, 4096, new Random(213_017L + seed), List.of(), disks);
        return new Field("uniform", 4096, seed, disks, List.of());
    }
    static Field known(int width, int count, int seed) {
        Random rng = new Random(1_500_001L * seed + 13L * width + count);
        List<Disk> disks = new ArrayList<>();
        List<Point> witness = new ArrayList<>();
        // Moving the pair together preserves the witnesses while changing alignment with every grid.
        int tx = 616 + (37 * seed) % BIN, ty = (49 * seed) % BIN;
        disks.add(new Disk(tx + 208, ty + 128, false)); witness.add(new Point(tx, ty));
        disks.add(new Disk(tx + 368, ty + 128, false)); witness.add(new Point(tx + 308, ty));
        disks.add(new Disk(width - PLACEMENT_RADIUS, PLACEMENT_RADIUS, false)); witness.add(new Point(width - PATCH, 0));
        disks.add(new Disk(PLACEMENT_RADIUS, width - PLACEMENT_RADIUS, false)); witness.add(new Point(0, width - PATCH));
        List<Point> sites = new ArrayList<>();
        for (int y = 600; y + PATCH + 200 <= width; y += 670)
            for (int x = 600; x + PATCH + 200 <= width; x += 670) sites.add(new Point(x, y));
        Collections.shuffle(sites, rng);
        for (Point site : sites.subList(0, count - 4)) {
            Point p = new Point(site.x + rng.nextInt(201), site.y + rng.nextInt(201));
            witness.add(p);
            disks.add(new Disk(p.x + 96, p.y + 128, false));
            if (rng.nextBoolean()) disks.add(new Disk(p.x + 160, p.y + 128, false));
        }
        // The largest group spans 64 pixels between centers. Even at half diameter,
        // two legal origins around that group are at most 288 pixels apart per axis.
        if (PATCH - 2 * R + 64 >= STRIDE) throw new AssertionError("Group-count upper bound no longer holds");
        for (int i = 0; i < witness.size(); i++) {
            Point p = witness.get(i);
            if (disks.stream().noneMatch(d -> complete(d, p))) throw new AssertionError("Empty witness");
            for (int j = 0; j < i; j++) if (conflicts(p, witness.get(j))) throw new AssertionError("Witness overlap");
        }
        return new Field("known" + count, width, seed, disks, witness);
    }

    record Window(Point origin, int whole, int onlyScattered, int[] ids, int grid) {}
    static class Proposer {
        final Field field;
        final Index index;
        final Set<Point> seen = new HashSet<>();
        final List<Window> candidates = new ArrayList<>();
        final int[] scratch;
        Proposer(Field f) {
            field = f;
            index = new Index(f.width, BIN);
            scratch = new int[f.disks.size()];
            for (int i = 0; i < f.disks.size(); i++) {
                Disk d = f.disks.get(i);
                index.add(d.x / BIN, d.y / BIN, i);
            }
        }
        // The reused buffer avoids an allocation per spatial query.
        int query(int x0, int y0, int x1, int y1) {
            int n = 0;
            for (int y = Math.max(0, y0 / BIN); y <= Math.min(index.columns - 1, y1 / BIN); y++)
                for (int x = Math.max(0, x0 / BIN); x <= Math.min(index.columns - 1, x1 / BIN); x++) {
                    var bin = index.cells[y * index.columns + x];
                    if (bin != null) for (int id : bin) scratch[n++] = id;
                }
            return n;
        }
        void offer(Point p, int grid) {
            if (!seen.add(p)) return;
            int n = query(p.x - R, p.y - R, p.x + PATCH + R, p.y + PATCH + R);
            int whole = 0, scattered = 0, used = 0;
            for (int i = 0; i < n; i++) {
                int id = scratch[i];
                Disk d = field.disks.get(id);
                if (!intersects(d, p)) continue;
                scratch[used++] = id;
                if (complete(d, p)) { whole++; if (d.scattered) scattered++; }
            }
            if (whole > 0) candidates.add(new Window(p, whole, whole == 1 && scattered == 1 ? 1 : 0,
                    Arrays.copyOf(scratch, used), grid));
        }
        Point centered(int x, int y) {
            return new Point(clamp(x - PATCH / 2, field.width - PATCH), clamp(y - PATCH / 2, field.width - PATCH));
        }
        void seed(int id, boolean group) {
            Disk d = field.disks.get(id);
            Point p = centered(d.x, d.y);
            offer(p, -1);
            if (!group) return;
            int n = query(p.x, p.y, p.x + PATCH - 1, p.y + PATCH - 1);
            int xmin = d.x, xmax = d.x, ymin = d.y, ymax = d.y;
            for (int i = 0; i < n; i++) {
                Disk a = field.disks.get(scratch[i]);
                if (a.x < p.x || a.y < p.y || a.x >= p.x + PATCH || a.y >= p.y + PATCH) continue;
                xmin = Math.min(xmin, a.x); xmax = Math.max(xmax, a.x);
                ymin = Math.min(ymin, a.y); ymax = Math.max(ymax, a.y);
            }
            if (xmax - xmin + 2 * R <= PATCH && ymax - ymin + 2 * R <= PATCH)
                offer(centered((xmin + xmax) / 2, (ymin + ymax) / 2), -1);
        }
        void generate(String method) {
            for (int grid = 0; grid < (method.equals("F") ? 1 : 4); grid++)
                for (int y = BIN * (grid / 2); y + PATCH <= field.width; y += STRIDE)
                    for (int x = BIN * (grid % 2); x + PATCH <= field.width; x += STRIDE)
                        offer(new Point(x, y), grid);
            if (method.equals("E") || method.equals("K") || method.equals("H")) {
                int last = field.width - PATCH;
                for (int pos = 0; pos <= last; pos += BIN) {
                    offer(new Point(pos, last), -1);
                    offer(new Point(last, pos), -1);
                }
                offer(new Point(last, last), -1);
            }
            if (method.equals("B") || method.equals("C") || method.equals("K") || method.equals("H")) {
                for (int k = 0; k < index.cells.length; k++) {
                    var bin = index.cells[k];
                    if (bin == null) continue;
                    int x = (k % index.columns) * BIN + BIN / 2, y = (k / index.columns) * BIN + BIN / 2;
                    int best = -1, distance = Integer.MAX_VALUE;
                    for (int id : bin) {
                        Disk d = field.disks.get(id);
                        int dist = sq(d.x - x) + sq(d.y - y);
                        if (dist < distance) { best = id; distance = dist; }
                    }
                    seed(best, method.equals("C"));
                    if (method.equals("H")) {
                        Disk d = field.disks.get(best);
                        int offset = PATCH / 2 - R;
                        for (int dy = -offset; dy <= offset; dy += 2 * offset)
                            for (int dx = -offset; dx <= offset; dx += 2 * offset)
                                offer(centered(d.x + dx, d.y + dy), -1);
                    }
                }
            } else if (method.equals("D")) {
                for (int i = 0; i < field.disks.size(); i++) seed(i, true);
            }
        }
    }

    static final Comparator<Window> ORDER = Comparator.comparingInt(Window::whole).reversed()
            .thenComparingInt(w -> w.origin.y).thenComparingInt(w -> w.origin.x);
    static class Layout {
        final List<Window> pool;
        final int columns;
        final int[] slots;
        final boolean[] chosen;
        Layout(int width, List<Window> pool) {
            this.pool = pool;
            columns = (width + STRIDE - 1) / STRIDE;
            slots = new int[columns * columns];
            Arrays.fill(slots, -1);
            chosen = new boolean[pool.size()];
        }
        int slot(Point p) { return p.y / STRIDE * columns + p.x / STRIDE; }
        // Return -1 for no conflict, -2 for several, or the sole blocking candidate's ID.
        int blocker(Point p) {
            int bx = p.x / STRIDE, by = p.y / STRIDE, found = -1;
            for (int y = Math.max(0, by - 1); y <= Math.min(columns - 1, by + 1); y++)
                for (int x = Math.max(0, bx - 1); x <= Math.min(columns - 1, bx + 1); x++) {
                    int id = slots[y * columns + x];
                    if (id >= 0 && conflicts(p, pool.get(id).origin)) {
                        if (found >= 0) return -2;
                        found = id;
                    }
                }
            return found;
        }
        void add(int i) { chosen[i] = true; slots[slot(pool.get(i).origin)] = i; }
        void fill() {
            for (int i = 0; i < pool.size(); i++)
                if (!chosen[i] && blocker(pool.get(i).origin) == -1) add(i);
        }
        int exchanges() {
            // Track the left/right/top/bottom alternative per sole blocker in each sweep.
            int[] extremes = new int[4 * pool.size()];
            int swaps = 0;
            while (true) {
                Arrays.fill(extremes, -1);
                boolean changed = false;
                for (int i = 0; i < pool.size(); i++) {
                    if (chosen[i]) continue;
                    Point p = pool.get(i).origin;
                    int blocker = blocker(p);
                    if (blocker < 0) continue;
                    for (int dir = 0; dir < 4; dir++) {
                        int k = 4 * blocker + dir, other = extremes[k];
                        if (other < 0) { extremes[k] = i; continue; }
                        Point q = pool.get(other).origin;
                        if (!conflicts(p, q)) {
                            chosen[blocker] = false;
                            slots[slot(pool.get(blocker).origin)] = -1;
                            add(other); add(i);
                            changed = true; swaps++;
                            break;
                        }
                        if (dir == 0 && p.x < q.x || dir == 1 && p.x > q.x ||
                            dir == 2 && p.y < q.y || dir == 3 && p.y > q.y) extremes[k] = i;
                    }
                    if (changed) break;
                }
                if (!changed) return swaps;
                fill();
            }
        }
        List<Window> windows() {
            List<Window> result = new ArrayList<>();
            for (int i = 0; i < chosen.length; i++) if (chosen[i]) result.add(pool.get(i));
            return result;
        }
    }

    static int target(int n) { return Math.min(Math.max(0, n - 15), Math.max(5, n / 5)); }
    static int root(int[] parent, int i) {
        while (parent[i] != i) { parent[i] = parent[parent[i]]; i = parent[i]; }
        return i;
    }
    static boolean[] assign(Field field, List<Window> windows) {
        return assign(field.seed, field.disks.size(), windows);
    }
    static boolean[] assign(int seed, int objectCount, List<Window> windows) {
        int n = windows.size();
        boolean[] val = new boolean[n];
        if (target(n) == 0) return val;
        int[] parent = new int[n], owner = new int[objectCount];
        Arrays.fill(owner, -1);
        for (int i = 0; i < n; i++) {
            parent[i] = i;
            for (int id : windows.get(i).ids) {
                if (owner[id] >= 0) parent[root(parent, i)] = root(parent, owner[id]);
                owner[id] = i;
            }
        }
        int[] sizes = new int[n];
        for (int i = 0; i < n; i++) sizes[root(parent, i)]++;
        List<Integer> groups = new ArrayList<>();
        for (int i = 0; i < n; i++) if (sizes[i] > 0) groups.add(i);
        Collections.shuffle(groups, new Random(0x5EEDL + seed));
        int cap = n - 15, best = 0, want = target(n);
        int[] from = new int[cap + 1];
        Arrays.fill(from, -1); from[0] = -2;
        for (int g : groups) {
            for (int s = cap; s >= sizes[g]; s--)
                if (from[s] == -1 && from[s - sizes[g]] != -1) from[s] = g;
            if (from[want] >= 0) { best = want; break; }
        }
        if (best == 0) for (int s = 1; s <= cap; s++)
            if (from[s] >= 0 && (best == 0 || Math.abs(s - want) < Math.abs(best - want))) best = s;
        boolean[] heldGroups = new boolean[n];
        while (best > 0) { int g = from[best]; heldGroups[g] = true; best -= sizes[g]; }
        for (int i = 0; i < n; i++) val[i] = heldGroups[root(parent, i)];
        return val;
    }
    record Plan(List<Window> windows, boolean[] val, int valCount, int coverage, int swaps) {}
    static Plan select(Field f, Proposer proposer, String method, boolean swap) {
        var pool = proposer.candidates;
        pool.sort(ORDER);
        Plan best = null;
        for (int grid = method.equals("F") ? 0 : -1; grid < (method.equals("F") ? 1 : 4); grid++) {
            Layout layout = new Layout(f.width, pool);
            if (grid >= 0) for (int i = 0; i < pool.size(); i++) if (pool.get(i).grid == grid) layout.add(i);
            if (!method.equals("F")) layout.fill();
            int swaps = swap ? layout.exchanges() : 0;
            List<Window> selected = layout.windows();
            boolean[] val = assign(f, selected);
            int nval = 0, coverage = 0;
            for (int i = 0; i < val.length; i++) {
                if (val[i]) nval++;
                coverage += selected.get(i).whole;
            }
            boolean feasible = nval > 0;
            if (best == null || feasible && best.valCount == 0 ||
                feasible == (best.valCount > 0) && (selected.size() > best.windows.size() ||
                    selected.size() == best.windows.size() && coverage > best.coverage))
                best = new Plan(selected, val, nval, coverage, swaps);
        }
        return best;
    }
    static void validate(Field f, Plan p) {
        if (!f.witnesses.isEmpty() && p.windows.size() > f.witnesses.size()) throw new AssertionError("Above optimum");
        int upper = 1 + (f.width - PATCH) / STRIDE;
        if (p.windows.size() > upper * upper || p.valCount > 0 && p.windows.size() - p.valCount < 15)
            throw new AssertionError("Invalid count");
        int[] role = new int[f.disks.size()];
        for (int i = 0; i < p.windows.size(); i++) {
            Window w = p.windows.get(i);
            Point q = w.origin;
            if (q.x < 0 || q.y < 0 || q.x + PATCH > f.width || q.y + PATCH > f.width) throw new AssertionError("Bounds");
            for (int j = 0; j < i; j++) if (conflicts(q, p.windows.get(j).origin)) throw new AssertionError("Overlap");
            int hits = 0, full = 0;
            for (int id = 0; id < f.disks.size(); id++) {
                Disk d = f.disks.get(id);
                if (!intersects(d, q)) continue;
                hits++;
                if (complete(d, q)) full++;
                int side = p.val[i] ? 1 : 2;
                if (role[id] != 0 && role[id] != side) throw new AssertionError("Instance leakage");
                role[id] = side;
            }
            if (full == 0 || full != w.whole || hits != w.ids.length) throw new AssertionError("Spatial query");
        }
    }
    static void checkSwap() {
        List<Window> test = new ArrayList<>();
        for (int x : new int[]{154, 0, 308})
            test.add(new Window(new Point(x, 0), x == 154 ? 2 : 1, 0, new int[0], -1));
        Layout layout = new Layout(4096, test);
        layout.fill();
        if (layout.windows().size() != 1 || layout.exchanges() != 1 || layout.windows().size() != 2)
            throw new AssertionError("One-for-two exchange");
    }
    record Measured(Field f, Plan p, int sparse, int sparseVal, int isolated, int isolatedVal) {}
    static void validateFixture(Field f) {
        Index seen = new Index(f.width, 2 * R);
        for (int id = 0; id < f.disks.size(); id++) {
            Disk d = f.disks.get(id);
            if (d.x < R || d.y < R || d.x + R > f.width || d.y + R > f.width)
                throw new AssertionError("Disk outside the slide");
            int bx = d.x / (2 * R), by = d.y / (2 * R);
            for (int y = Math.max(0, by - 1); y <= Math.min(seen.columns - 1, by + 1); y++)
                for (int x = Math.max(0, bx - 1); x <= Math.min(seen.columns - 1, bx + 1); x++) {
                    var near = seen.cells[y * seen.columns + x];
                    if (near != null) for (int other : near) {
                        Disk b = f.disks.get(other);
                        if (sq(d.x - b.x) + sq(d.y - b.y) < sq(2 * R))
                            throw new AssertionError("Intersecting synthetic disks");
                    }
                }
            seen.add(bx, by, id);
        }
    }
    static final com.sun.management.ThreadMXBean THREAD =
            (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
    static Measured measure(Field f, String method, boolean swap, PrintWriter out) {
        validateFixture(f);
        long b = THREAD.getCurrentThreadAllocatedBytes(), t = System.nanoTime();
        Proposer proposer = new Proposer(f);
        proposer.generate(method);
        long mid = System.nanoTime();
        Plan p = select(f, proposer, method, swap);
        long end = System.nanoTime(), bytes = THREAD.getCurrentThreadAllocatedBytes() - b;
        validate(f, p);
        int sparse = 0, sparseVal = 0, isolated = 0, isolatedVal = 0;
        for (int i = 0; i < p.val.length; i++) {
            Window w = p.windows.get(i);
            if (w.onlyScattered == 1) {
                sparse++;
                if (p.val[i]) sparseVal++;
                if (w.ids.length == 1) { isolated++; if (p.val[i]) isolatedVal++; }
            }
        }
        if (out != null) out.printf(Locale.ROOT,
                "%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%d%n",
                f.family, f.width, f.seed, f.disks.size(), proposer.seen.size(), proposer.candidates.size(),
                p.windows.size(), p.windows.size() - p.valCount, p.valCount, p.coverage, sparse - sparseVal, sparseVal,
                isolated - isolatedVal, isolatedVal, p.swaps, f.witnesses.size(), (mid-t)/1e6, (end-mid)/1e6,
                (end-t)/1e6, bytes);
        return new Measured(f, p, sparse, sparseVal, isolated, isolatedVal);
    }
    static void pooled(List<Measured> four, PrintWriter out) {
        int n = four.stream().mapToInt(m -> m.p.windows.size()).sum();
        int target = target(n), best = -1, gap = Integer.MAX_VALUE;
        for (int i = 0; i < four.size(); i++) {
            int size = four.get(i).p.windows.size();
            if (size >= Math.min(5, target) && n - size >= 15 && Math.abs(size - target) < gap) {
                best = i; gap = Math.abs(size - target);
            }
        }
        if (best < 0) throw new AssertionError("Four-image fixture lacks whole-image holdout");
        Measured val = four.get(best);
        int sparse = four.stream().mapToInt(Measured::sparse).sum();
        int isolated = four.stream().mapToInt(Measured::isolated).sum();
        out.printf(Locale.ROOT, "%d,%d,%s,%d,%d,%d,%d,%d,%d,%d%n", val.f.seed, val.f.width,
                val.f.family, n, n-val.p.windows.size(), val.p.windows.size(),
                sparse - val.sparse, val.sparse, isolated - val.isolated, val.isolated);
    }
    public static void main(String[] args) throws Exception {
        if (args.length != 3 || !Arrays.asList(METHODS).contains(args[0]) ||
                !Set.of("greedy","swap").contains(args[1])) throw new IllegalArgumentException("METHOD greedy|swap OUTPUT_DIR");
        String method = args[0], name = args[0] + "-" + args[1];
        boolean swap = args[1].equals("swap");
        Path dir = Files.createDirectories(Path.of(args[2]));
        THREAD.setThreadAllocatedMemoryEnabled(true);
        checkSwap();
        for (int i = 101; i <= 105; i++) {
            measure(known(4096, 16, i), method, swap, null);
            measure(clustered(10000, 256, i), method, swap, null);
            measure(uniform(i), method, swap, null);
        }
        System.gc();
        var heaps = ManagementFactory.getMemoryPoolMXBeans().stream()
                .filter(p -> p.getType() == MemoryType.HEAP).toList();
        heaps.forEach(MemoryPoolMXBean::resetPeakUsage);
        try (var rows = new PrintWriter(Files.newBufferedWriter(dir.resolve(name + ".csv")));
             var sets = new PrintWriter(Files.newBufferedWriter(dir.resolve(name + "-sets.csv")))) {
            rows.println("family,width,seed,objects,unique,eligible,windows,train,val,coverage,sparseTrain,sparseVal,isolatedTrain,isolatedVal,swaps,optimum,genMs,selectMs,totalMs,bytes");
            sets.println("seed,heldWidth,heldFamily,windows,train,val,sparseTrain,sparseVal,isolatedTrain,isolatedVal");
            for (int seed = 0; seed < 20; seed++) {
                List<Measured> four = new ArrayList<>();
                for (int width : new int[]{4096, 10000}) {
                    for (int k = 14; k <= 21; k++) measure(known(width,k,seed), method,swap,rows);
                    for (int s : new int[]{512,256}) four.add(measure(clustered(width,s,seed), method,swap,rows));
                }
                pooled(four, sets);
                measure(uniform(seed), method,swap,rows);
            }
        }
        long peak = heaps.stream().mapToLong(p -> p.getPeakUsage().getUsed()).sum();
        Files.writeString(dir.resolve(name + "-heap.txt"), Long.toString(peak));
        System.out.printf(Locale.ROOT, "%s completed, heap-pool peaks %.1f MiB%n", name, peak / 1048576.);
    }
}

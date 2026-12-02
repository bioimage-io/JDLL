import java.io.*;
import java.lang.management.*;
import java.nio.file.*;
import java.util.*;

/** Reuses the 2D packing kernel because two allowed Z origins differ by at most 18. */
public class VolumeBenchmark extends ProposalBenchmark {
    static final int DEPTH = 50, PZ = 32, PLACEMENT_RZ = 4, SZ = 40, BZ = SZ / 2, LAST_Z = DEPTH - PZ;
    static final int RZ = HALF_DIAMETER ? PLACEMENT_RZ / 2 : PLACEMENT_RZ;
    record Pos(int x, int y, int z) {}
    record Object3(Pos center, boolean scattered) {}
    record Box(Pos origin, int w, int h, int d) {
        boolean overlaps(Box b) {
            return origin.x < b.origin.x + b.w && b.origin.x < origin.x + w &&
                   origin.y < b.origin.y + b.h && b.origin.y < origin.y + h &&
                   origin.z < b.origin.z + b.d && b.origin.z < origin.z + d;
        }
    }
    record Volume(String family, int width, int seed, List<Object3> objects, int optimum) {}
    static int gap(int p, int start, int length) { return Math.max(0, Math.max(start - p, p - start - length)); }
    static boolean hits(Pos a, Pos p, int w, int h, int d) {
        return squaredDistanceToBox(a,p,w,h,d) < R * R;
    }
    static int squaredDistanceToBox(Pos a, Pos p, int w, int h, int d) {
        return sq(gap(a.x,p.x,w)) + sq(gap(a.y,p.y,h)) + sq(8 * gap(a.z,p.z,d));
    }
    static boolean inside(Pos a, Pos p) {
        return a.x-R >= p.x && a.y-R >= p.y && a.z-RZ >= p.z &&
               a.x+R <= p.x+PATCH && a.y+R <= p.y+PATCH && a.z+RZ <= p.z+PZ;
    }
    static boolean placementOverlap(Pos a, Pos b) {
        return sq(a.x-b.x) + sq(a.y-b.y) + sq(8*(a.z-b.z)) < sq(2*PLACEMENT_RADIUS);
    }
    static int sample(Random rng, int start, int length, int radius) {
        return start + radius + rng.nextInt(length - 2*radius + 1);
    }
    static class Fixture {
        final Random rng;
        final int width;
        final Index index;
        final List<Object3> objects = new ArrayList<>();
        final List<Box> fields = new ArrayList<>();
        Fixture(int width, long seed) {
            this.width = width;
            rng = new Random(seed);
            index = new Index(width, 2*PLACEMENT_RADIUS);
        }
        void addField(int side, int depth, int count) {
            for (int tries = 0; tries < 100_000; tries++) {
                Pos p = new Pos(rng.nextInt(width-side+1), rng.nextInt(width-side+1), rng.nextInt(DEPTH-depth+1));
                Box b = new Box(p,side,side,depth);
                if (fields.stream().noneMatch(b::overlaps)) {
                    fields.add(b);
                    populate(b, count, false);
                    return;
                }
            }
            throw new AssertionError("Field placement");
        }
        boolean collides(Pos p) {
            int bx = p.x/(2*PLACEMENT_RADIUS), by = p.y/(2*PLACEMENT_RADIUS);
            for (int y = Math.max(0,by-1); y <= Math.min(index.columns-1,by+1); y++)
                for (int x = Math.max(0,bx-1); x <= Math.min(index.columns-1,bx+1); x++) {
                    var near = index.cells[y*index.columns+x];
                    if (near != null) for (int id : near) if (placementOverlap(p,objects.get(id).center)) return true;
                }
            return false;
        }
        void populate(Box b, int count, boolean scattered) {
            for (int added = 0, tries = 0; added < count; tries++) {
                if (tries > 1_000_000) throw new AssertionError("Object placement");
                Pos p = new Pos(sample(rng,b.origin.x,b.w,PLACEMENT_RADIUS), sample(rng,b.origin.y,b.h,PLACEMENT_RADIUS),
                                sample(rng,b.origin.z,b.d,PLACEMENT_RZ));
                if (scattered && fields.stream().anyMatch(a ->
                        squaredDistanceToBox(p,a.origin,a.w,a.h,a.d) < sq(PLACEMENT_RADIUS))) continue;
                if (collides(p)) continue;
                index.add(p.x/(2*PLACEMENT_RADIUS), p.y/(2*PLACEMENT_RADIUS), objects.size());
                objects.add(new Object3(p,scattered));
                added++;
            }
        }
    }
    static Volume makeVolume(int width, int side, int seed) {
        Fixture f = new Fixture(width, 900_001L*seed + 401L*width + side);
        if (side > 0) {
            for (int i=0; i<(side==512 ? 10 : 30); i++) f.addField(side, side/16, side==512 ? 56 : 7);
            for (int i=0; i<3+seed%2; i++) f.addField(232,16,10);
        }
        f.populate(new Box(new Pos(0,0,0),width,width,DEPTH), side==0 ? 2000 : 100, true);
        return new Volume(side==0 ? "uniform" : "regions"+side, width,seed,f.objects,0);
    }
    static Volume knownVolume(int width, int count, int seed) {
        Field xy = known(width,count,seed);
        Random rng = new Random(717_337L*seed + width + count);
        List<Object3> objects = new ArrayList<>();
        // The first two groups form the close pair in the 2D certificate.
        int pairZ = sample(rng,0,DEPTH,PLACEMENT_RZ);
        Set<Integer> assigned = new HashSet<>();
        for (int k=0; k<count; k++) {
            Point q = xy.witnesses().get(k);
            int z = k<2 ? pairZ : k==2 ? PLACEMENT_RZ : k==3 ? DEPTH-PLACEMENT_RZ : sample(rng,0,DEPTH,PLACEMENT_RZ);
            Pos witness = new Pos(q.x(),q.y(),clamp(z-PZ/2,LAST_Z));
            int found = 0;
            for (int i=0;i<xy.disks().size();i++) {
                Disk disk = xy.disks().get(i);
                if (!complete(disk,q,PLACEMENT_RADIUS)) continue;
                Pos p = new Pos(disk.x(),disk.y(),z);
                if (!assigned.add(i) || !inside(p,witness)) throw new AssertionError("Invalid 3D witness");
                objects.add(new Object3(p,false));
                found++;
            }
            if (found==0) throw new AssertionError("Empty group");
        }
        if (assigned.size()!=xy.disks().size()) throw new AssertionError("Incomplete witness assignment");
        return new Volume("known"+count,width,seed,objects,count);
    }

    static class Candidates {
        final Volume volume;
        final Index index;
        final int binXY, binZ;
        final int[] scratch;
        final Set<Pos> seen = new HashSet<>();
        final List<Window> pool = new ArrayList<>();
        final Map<Window,Integer> zOrigins = new IdentityHashMap<>();
        Candidates(Volume v) {
            this(v,BIN,BZ);
        }
        Candidates(Volume v,int binXY,int binZ) {
            volume = v;
            this.binXY=binXY;
            this.binZ=binZ;
            index = new Index(v.width,binXY);
            scratch = new int[v.objects.size()];
            for (int i=0;i<v.objects.size();i++) {
                Pos p = v.objects.get(i).center;
                index.add(p.x/binXY,p.y/binXY,i);
            }
        }
        int nearby(Pos p, int margin) {
            int count=0;
            for (int y=Math.max(0,(p.y-margin)/binXY); y<=Math.min(index.columns-1,(p.y+PATCH+margin)/binXY); y++)
                for (int x=Math.max(0,(p.x-margin)/binXY); x<=Math.min(index.columns-1,(p.x+PATCH+margin)/binXY); x++) {
                    var cell=index.cells[y*index.columns+x];
                    if (cell!=null) for(int id:cell) scratch[count++]=id;
                }
            return count;
        }
        void offer(Pos p,int grid) {
            if (!seen.add(p)) return;
            int n=nearby(p,R), used=0, full=0, scattered=0;
            for(int i=0;i<n;i++) {
                int id=scratch[i];
                Object3 a=volume.objects.get(id);
                if (!hits(a.center,p,PATCH,PATCH,PZ)) continue;
                scratch[used++]=id;
                if (inside(a.center,p)) { full++; if (a.scattered) scattered++; }
            }
            if (full==0) return;
            Window w=new Window(new Point(p.x,p.y),full,full==1 && scattered==1 ? 1 : 0,Arrays.copyOf(scratch,used),grid);
            pool.add(w);
            zOrigins.put(w,p.z);
        }
        Pos centered(int x,int y,int z) {
            return new Pos(clamp(x-PATCH/2,volume.width-PATCH),clamp(y-PATCH/2,volume.width-PATCH),clamp(z-PZ/2,LAST_Z));
        }
        void groupAt(Pos p, Pos seed) {
            int n=nearby(p,0);
            int xmin=seed.x,xmax=seed.x,ymin=seed.y,ymax=seed.y,zmin=seed.z,zmax=seed.z;
            for(int i=0;i<n;i++) {
                Pos a=volume.objects.get(scratch[i]).center;
                if(a.x<p.x || a.y<p.y || a.z<p.z || a.x>=p.x+PATCH || a.y>=p.y+PATCH || a.z>=p.z+PZ) continue;
                xmin=Math.min(xmin,a.x); xmax=Math.max(xmax,a.x);
                ymin=Math.min(ymin,a.y); ymax=Math.max(ymax,a.y);
                zmin=Math.min(zmin,a.z); zmax=Math.max(zmax,a.z);
            }
            if(xmax-xmin+2*R<=PATCH && ymax-ymin+2*R<=PATCH && zmax-zmin+2*RZ<=PZ)
                offer(centered((xmin+xmax)/2,(ymin+ymax)/2,(zmin+zmax)/2),-1);
        }
        void seed(int id,String method) {
            Pos a=volume.objects.get(id).center, p=centered(a.x,a.y,a.z);
            offer(p,-1);
            if(method.equals("D") || method.equals("C")) groupAt(p,a);
            if(method.equals("H")) {
                int xy=PATCH/2-R,z=PZ/2-RZ;
                for(int dz : new int[]{-z,z}) for(int dy : new int[]{-xy,xy}) for(int dx : new int[]{-xy,xy})
                    offer(centered(a.x+dx,a.y+dy,a.z+dz),-1);
            }
        }
        void addGrids(String method) {
            int last=volume.width-PATCH;
            for(int g=0;g<(method.equals("F")?1:8);g++) {
                int z=(g/4)*Math.min(BZ,LAST_Z);
                for(int y=((g/2)%2)*BIN;y<=last;y+=STRIDE)
                    for(int x=(g%2)*BIN;x<=last;x+=STRIDE) offer(new Pos(x,y,z),g);
            }
            if(method.equals("E") || method.equals("K") || method.equals("H"))
                for(int z : new int[]{0,LAST_Z}) {
                    for(int i=0;i<=last;i+=BIN) { offer(new Pos(last,i,z),-1); offer(new Pos(i,last,z),-1); }
                    offer(new Pos(last,last,z),-1);
                }
        }
        void generate(String method) {
            addGrids(method);
            if(method.equals("D")) {
                for(int i=0;i<volume.objects.size();i++) seed(i,method);
            } else if(!method.equals("F") && !method.equals("A") && !method.equals("E")) {
                int slabs=(DEPTH+binZ-1)/binZ;
                int[] best=new int[slabs],score=new int[slabs];
                for(int k=0;k<index.cells.length;k++) {
                    if(index.cells[k]==null) continue;
                    Arrays.fill(best,-1);
                    int bx=(k%index.columns)*binXY+binXY/2,by=(k/index.columns)*binXY+binXY/2;
                    for(int id:index.cells[k]) {
                        Pos a=volume.objects.get(id).center;
                        int slab=a.z/binZ;
                        int distance=sq(binZ)*(sq(a.x-bx)+sq(a.y-by))+sq(binXY)*sq(a.z-(slab*binZ+binZ/2));
                        if(best[slab]<0 || distance<score[slab]) { best[slab]=id; score[slab]=distance; }
                    }
                    for(int id:best) if(id>=0) seed(id,method);
                }
            }
        }
    }

    static Plan choose(Candidates c,String method,boolean swap) {
        c.pool.sort(ORDER.thenComparingInt(c.zOrigins::get));
        Plan best=null;
        boolean fixed=method.equals("F");
        for(int g=fixed?0:-1;g<(fixed?1:8);g++) {
            Layout layout=new Layout(c.volume.width,c.pool);
            if(g>=0) for(int i=0;i<c.pool.size();i++) if(c.pool.get(i).grid()==g) layout.add(i);
            if(!fixed) layout.fill();
            int swaps=swap ? layout.exchanges() : 0;
            List<Window> selected=layout.windows();
            boolean[] val=assign(c.volume.seed,c.volume.objects.size(),selected);
            int nval=0,coverage=0;
            for(int i=0;i<val.length;i++) {
                if(val[i]) nval++;
                coverage+=selected.get(i).whole();
            }
            if(best==null || selected.size()>best.windows().size() ||
                    selected.size()==best.windows().size() &&
                    (nval>0 && best.valCount()==0 || (nval>0)==(best.valCount()>0) && coverage>best.coverage()))
                best=new Plan(selected,val,nval,coverage,swaps);
        }
        return best;
    }

    static void check(Volume v,Candidates c,Plan plan) {
        int side=1+(v.width-PATCH)/STRIDE;
        if(plan.windows().size()>side*side || v.optimum>0 && plan.windows().size()>v.optimum)
            throw new AssertionError("Above certified bound");
        int[] roles=new int[v.objects.size()];
        BitSet expected=new BitSet(v.objects.size()),actual=new BitSet(v.objects.size());
        for(int i=0;i<plan.windows().size();i++) {
            Window w=plan.windows().get(i);
            Pos p=new Pos(w.origin().x(),w.origin().y(),c.zOrigins.get(w));
            if(p.x<0 || p.y<0 || p.z<0 || p.x+PATCH>v.width || p.y+PATCH>v.width || p.z+PZ>DEPTH)
                throw new AssertionError("Outside volume");
            for(int j=0;j<i;j++) {
                Window other=plan.windows().get(j);
                if(conflicts(w.origin(),other.origin()) && Math.abs(p.z-c.zOrigins.get(other))<SZ)
                    throw new AssertionError("Overlapping buffered volumes");
            }
            expected.clear(); actual.clear();
            for(int id:w.ids()) actual.set(id);
            int full=0,role=plan.val()[i]?1:2;
            for(int id=0;id<v.objects.size();id++) {
                Pos a=v.objects.get(id).center;
                if(!hits(a,p,PATCH,PATCH,PZ)) continue;
                expected.set(id);
                if(inside(a,p)) full++;
                if(roles[id]!=0 && roles[id]!=role) throw new AssertionError("Instance leakage");
                roles[id]=role;
            }
            if(full==0 || full!=w.whole() || !actual.equals(expected)) throw new AssertionError("Content mismatch");
        }
    }
    static void measure(Volume v,String method,boolean swap,PrintWriter out) {
        long bytes=THREAD.getCurrentThreadAllocatedBytes(),start=System.nanoTime();
        Candidates c=new Candidates(v);
        c.generate(method);
        long mid=System.nanoTime();
        Plan p=choose(c,method,swap);
        long end=System.nanoTime();
        bytes=THREAD.getCurrentThreadAllocatedBytes()-bytes;
        check(v,c,p);
        if(out==null) return;
        int[] sparse=new int[2],isolated=new int[2];
        for(int i=0;i<p.windows().size();i++) {
            Window w=p.windows().get(i);
            if(w.onlyScattered()==0) continue;
            int side=p.val()[i]?1:0;
            sparse[side]++;
            if(w.ids().length==1) isolated[side]++;
        }
        out.printf(Locale.ROOT,"%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f,%d%n",
                method+(swap?"-swap":"-greedy"),v.family,v.width,v.seed,v.objects.size(),c.seen.size(),c.pool.size(),
                p.windows().size(),p.windows().size()-p.valCount(),p.valCount(),p.coverage(),sparse[0],sparse[1],
                isolated[0],isolated[1],p.swaps(),v.optimum,(mid-start)/1e6,(end-mid)/1e6,(end-start)/1e6,bytes);
    }
    static void geometryChecks() {
        if(LAST_Z>=SZ) throw new AssertionError("The XY packing shortcut requires shallow volumes");
        Pos core=new Pos(0,0,0);
        if(!inside(new Pos(R,R,RZ),core) || !inside(new Pos(R,R,PZ-RZ),core) ||
                inside(new Pos(R,R,PZ-RZ+1),core) || hits(new Pos(R,R,PZ+RZ),core,PATCH,PATCH,PZ) ||
                !hits(new Pos(R,R,PZ+RZ-1),core,PATCH,PATCH,PZ) ||
                hits(new Pos(PATCH+24,128,PZ+3),core,PATCH,PATCH,PZ))
            throw new AssertionError("Ellipsoid containment or intersection");
        checkSwap();
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=3 || !Arrays.asList(METHODS).contains(args[0]) || !Set.of("swap","greedy").contains(args[1]))
            throw new IllegalArgumentException("METHOD greedy|swap RAW_DIR");
        String method=args[0], name=method+"-"+args[1];
        boolean swap=args[1].equals("swap");
        Path raw=Files.createDirectories(Path.of(args[2]));
        THREAD.setThreadAllocatedMemoryEnabled(true);
        geometryChecks();
        for(int seed=101;seed<=105;seed++) {
            measure(knownVolume(4096,16,seed),method,swap,null);
            measure(makeVolume(10000,256,seed),method,swap,null);
            measure(makeVolume(4096,0,seed),method,swap,null);
        }
        System.gc();
        var pools=ManagementFactory.getMemoryPoolMXBeans().stream().filter(p->p.getType()==MemoryType.HEAP).toList();
        pools.forEach(MemoryPoolMXBean::resetPeakUsage);
        try(var out=new PrintWriter(Files.newBufferedWriter(raw.resolve(name+".csv")))) {
            out.println("variant,family,width,seed,objects,unique,eligible,windows,train,val,coverage,sparseTrain,sparseVal,isolatedTrain,isolatedVal,swaps,optimum,genMs,selectMs,totalMs,bytes");
            for(int seed=0;seed<20;seed++) {
                for(int width:new int[]{4096,10000}) {
                    for(int n=14;n<=21;n++) measure(knownVolume(width,n,seed),method,swap,out);
                    for(int side:new int[]{512,256}) measure(makeVolume(width,side,seed),method,swap,out);
                }
                measure(makeVolume(4096,0,seed),method,swap,out);
            }
            if(out.checkError()) throw new IOException("Writing "+name);
        }
        long peak=pools.stream().mapToLong(p->p.getPeakUsage().getUsed()).sum();
        Files.writeString(raw.resolve(name+"-heap.txt"),Long.toString(peak));
        System.out.printf(Locale.ROOT,"%s complete, heap-pool peaks %.1f MiB%n",name,peak/1048576.);
    }
}

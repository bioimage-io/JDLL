import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Paired coverage study. All coordinates refer to the unpadded source. */
public class PaddedBenchmark extends VolumeBenchmark {
    static final int STEP = 272, ZSTEP = 34;
    static int ceilDiv(int n, int d) { return (n+d-1)/d; }

    static class Axis {
        final int length, patch, step, min, max, gridStart, coverStart, coverCount;
        Axis(int length, int patch, int step, boolean pad) {
            this.length=length; this.patch=patch; this.step=step;
            coverCount=ceilDiv(length,patch);
            int coverExtra=coverCount*patch-length;
            int gridCount=ceilDiv(length+step-patch,step);
            int gridExtra=patch+(gridCount-1)*step-length;
            gridStart=pad ? -(gridExtra/2) : 0;
            coverStart=pad ? -(coverExtra/2) : 0;
            int extra=pad ? Math.max(gridExtra,coverExtra) : 0;
            min=-(extra/2);
            max=length-patch+(extra+1)/2;
        }
        int clampOrigin(int x) { return Math.min(max,Math.max(min,x)); }
        boolean onCover(int x) {
            int offset=x-coverStart;
            return offset>=0 && offset%patch==0 && offset/patch<coverCount;
        }
        int phase(int shifted) { return Math.min(max,gridStart+shifted*(step/2)); }
        int[] edgeGrid() {
            var coordinates=new TreeSet<Integer>();
            for(int i=gridStart;i<=max;i+=step/2) coordinates.add(i);
            coordinates.add(min); coordinates.add(max);
            coordinates.add(0); coordinates.add(length-patch);
            return coordinates.stream().mapToInt(Integer::intValue).toArray();
        }
        boolean edge(int x) { return x==min || x==max || x==0 || x==length-patch; }
    }

    static class ThreeDimensionalCandidates extends Candidates {
        final Axis xy,z;
        final boolean pad;
        ThreeDimensionalCandidates(Volume v, boolean pad) {
            super(v,STEP/2,ZSTEP/2);
            this.pad=pad;
            xy=new Axis(v.width(),PATCH,STEP,pad);
            z=new Axis(DEPTH,PZ,ZSTEP,pad);
        }
        int phases() { return 8; }
        boolean onCover(int x,int y,int depth) { return xy.onCover(x) && xy.onCover(y) && z.onCover(depth); }
        boolean[] split(List<Window> selected) { return assign(volume.seed(),volume.objects().size(),selected); }
        Packing packing(Positions positions) { return new Packing(positions); }
        @Override Pos centered(int cx,int cy,int cz) {
            return new Pos(xy.clampOrigin(cx-PATCH/2),xy.clampOrigin(cy-PATCH/2),z.clampOrigin(cz-PZ/2));
        }
        @Override void addGrids(String method) {
            int phases=method.equals("F")?1:8;
            for(int g=0;g<phases;g++)
                for(int k=z.phase(g/4);k<=z.max;k+=ZSTEP)
                    for(int j=xy.phase((g/2)%2);j<=xy.max;j+=STEP)
                        for(int i=xy.phase(g%2);i<=xy.max;i+=STEP) offer(new Pos(i,j,k),g);
            if(phases==1) return;
            if(pad) {
                for(int k=0;k<z.coverCount;k++) for(int j=0;j<xy.coverCount;j++) for(int i=0;i<xy.coverCount;i++)
                    offer(new Pos(xy.coverStart+i*PATCH,xy.coverStart+j*PATCH,z.coverStart+k*PZ),8);
            }
            if(method.equals("E") || method.equals("K") || method.equals("H")) {
                int[] pos=xy.edgeGrid();
                for(int k:z.edgeGrid()) for(int j:pos) for(int i:pos)
                    if(xy.edge(i) || xy.edge(j) || z.edge(k)) offer(new Pos(i,j,k),-1);
            }
        }
    }

    /** One selected origin per stride-sized bin; check neighboring bins in XYZ. */
    static class Positions {
        final ThreeDimensionalCandidates c;
        final int[] x,y,z,bin;
        final int columns,layers;
        Positions(ThreeDimensionalCandidates c) {
            this.c=c;
            columns=1+(c.xy.max-c.xy.min)/STEP;
            layers=1+(c.z.max-c.z.min)/ZSTEP;
            int n=c.pool.size();
            x=new int[n]; y=new int[n]; z=new int[n]; bin=new int[n];
            for(int i=0;i<n;i++) {
                Window w=c.pool.get(i);
                x[i]=w.origin().x(); y[i]=w.origin().y(); z[i]=c.zOrigins.get(w);
                bin[i]=(((z[i]-c.z.min)/ZSTEP*columns+(y[i]-c.xy.min)/STEP)*columns+(x[i]-c.xy.min)/STEP);
            }
        }
        boolean overlaps(int a,int b) {
            return Math.abs(x[a]-x[b])<STEP && Math.abs(y[a]-y[b])<STEP && Math.abs(z[a]-z[b])<ZSTEP;
        }
        int coord(int i,int axis) { return axis==0 ? x[i] : axis==1 ? y[i] : z[i]; }
    }
    static class Packing {
        final Positions p;
        final boolean[] selected;
        final int[] slots;
        Packing(Positions p) {
            this.p=p;
            selected=new boolean[p.x.length];
            slots=new int[p.columns*p.columns*p.layers];
            Arrays.fill(slots,-1);
        }
        int blocker(int i) {
            int index=p.bin[i], col=p.columns;
            int bx=index%col, by=(index/col)%col, bz=index/(col*col), found=-1;
            for(int z=Math.max(0,bz-1);z<=Math.min(p.layers-1,bz+1);z++)
                for(int y=Math.max(0,by-1);y<=Math.min(col-1,by+1);y++) {
                    int row=(z*col+y)*col;
                    for(int x=Math.max(0,bx-1);x<=Math.min(col-1,bx+1);x++) {
                        int j=slots[row+x];
                        if(j>=0 && p.overlaps(i,j)) {
                            if(found>=0) return -2;
                            found=j;
                        }
                    }
                }
            return found;
        }
        void add(int i) { selected[i]=true; slots[p.bin[i]]=i; }
        void remove(int i) { selected[i]=false; slots[p.bin[i]]=-1; }
        void fill() {
            for(int i=0;i<selected.length;i++)
                if(!selected[i] && blocker(i)==-1) add(i);
        }
        int improve() {
            int[] extremes=new int[6*selected.length];
            int swaps=0;
            while(true) {
                Arrays.fill(extremes,-1);
                boolean changed=false;
                for(int i=0;i<selected.length && !changed;i++) {
                    if(selected[i]) continue;
                    int b=blocker(i);
                    if(b<0) continue;
                    for(int dir=0;dir<6;dir++) {
                        int k=6*b+dir, j=extremes[k];
                        if(j<0) { extremes[k]=i; continue; }
                        if(!p.overlaps(i,j)) {
                            remove(b);
                            add(i); add(j); swaps++; changed=true;
                            break;
                        }
                        int delta=p.coord(i,dir/2)-p.coord(j,dir/2);
                        if(dir%2==0 ? delta<0 : delta>0) extremes[k]=i;
                    }
                }
                if(!changed) return swaps;
                fill();
            }
        }
    }
    static Plan choose3D(ThreeDimensionalCandidates c,String method,boolean swap) {
        c.pool.sort(ORDER.thenComparingInt(c.zOrigins::get));
        Positions p=new Positions(c);
        Plan best=null;
        boolean fixed=method.equals("F");
        int starts=fixed ? 1 : c.phases()+(c.pad?1:0);
        for(int g=fixed?0:-1;g<starts;g++) {
            Packing pack=c.packing(p);
            if(g>=0) for(int i=0;i<c.pool.size();i++) {
                boolean seed=g==c.phases() ? c.onCover(p.x[i],p.y[i],p.z[i])
                                  : c.pool.get(i).grid()==g;
                if(seed && pack.blocker(i)==-1) pack.add(i);
            }
            if(!fixed) pack.fill();
            int swaps=swap ? pack.improve() : 0;
            List<Window> windows=new ArrayList<>();
            int coverage=0;
            for(int i=0;i<pack.selected.length;i++) if(pack.selected[i]) {
                Window w=c.pool.get(i); windows.add(w); coverage+=w.whole();
            }
            boolean[] val=c.split(windows);
            int nval=0;
            for(boolean held:val) if(held) nval++;
            if(best==null || windows.size()>best.windows().size() ||
                    windows.size()==best.windows().size() && (nval>0 && best.valCount()==0 ||
                            (nval>0)==(best.valCount()>0) && coverage>best.coverage()))
                best=new Plan(windows,val,nval,coverage,swaps);
        }
        return best;
    }

    record Geometry(Candidates c, Plan plan) {
        Pos origin(Window w) { return new Pos(w.origin().x(),w.origin().y(),c.zOrigins.get(w)); }
    }
    record Counts(byte[] status, int whole, int partial, int outside, int padded, int zSeparatedPairs) {}
    static Counts coverage(Volume v,Geometry geo,boolean earlier) {
        byte[] status=new byte[v.objects().size()],roles=new byte[status.length];
        BitSet expected=new BitSet(status.length), indexed=new BitSet(status.length);
        Plan plan=geo.plan;
        int padded=0,pairs=0;
        for(int i=0;i<plan.windows().size();i++) {
            Window w=plan.windows().get(i);
            Pos p=geo.origin(w);
            boolean outer=p.x()<0 || p.y()<0 || p.z()<0 || p.x()+PATCH>v.width() ||
                    p.y()+PATCH>v.width() || p.z()+PZ>DEPTH;
            if(outer) padded++;
            if(earlier && outer) throw new AssertionError("Unexpected padding in baseline");
            if(geo.c instanceof ThreeDimensionalCandidates c &&
                    (c.xy.clampOrigin(p.x())!=p.x() || c.xy.clampOrigin(p.y())!=p.y() || c.z.clampOrigin(p.z())!=p.z()))
                throw new AssertionError("Origin outside permitted padded extent");
            for(int j=0;j<i;j++) {
                Pos q=geo.origin(plan.windows().get(j));
                int stride=earlier?STRIDE:STEP, zstride=earlier?SZ:ZSTEP;
                if(Math.abs(p.x()-q.x())<stride && Math.abs(p.y()-q.y())<stride) {
                    if(Math.abs(p.z()-q.z())<zstride) throw new AssertionError("Buffered overlap");
                    pairs++;
                }
            }
            expected.clear(); indexed.clear();
            for(int id:w.ids()) indexed.set(id);
            int whole=0;
            byte role=(byte)(plan.val()[i]?2:1);
            for(int id=0;id<status.length;id++) {
                Pos obj=v.objects().get(id).center();
                if(!hits(obj,p,PATCH,PATCH,PZ)) continue;
                expected.set(id);
                if(roles[id]!=0 && roles[id]!=role) throw new AssertionError("Instance crosses split");
                roles[id]=role;
                if(inside(obj,p)) { status[id]=2; whole++; }
                else if(status[id]==0) status[id]=1;
            }
            if(whole==0 || whole!=w.whole() || !expected.equals(indexed)) throw new AssertionError("Scored core mismatch");
        }
        int whole=0,partial=0;
        for(byte b:status) { if(b==2) whole++; if(b==1) partial++; }
        if(whole!=plan.coverage() || plan.windows().size()>whole) throw new AssertionError("Duplicate complete object");
        if(v.optimum()>0 && (earlier || !HALF_DIAMETER) && plan.windows().size()>v.optimum())
            throw new AssertionError("Exceeded certified group bound");
        return new Counts(status,whole,partial,status.length-whole-partial,padded,pairs);
    }

    static int overlap(int a,int b,int c,int d) { return Math.max(0,Math.min(b,d)-Math.max(a,c)); }
    static boolean permitted(Volume v,Pos p,List<Pos> val) {
        int x0=Math.max(p.x(),0),x1=Math.min(p.x()+PATCH,v.width());
        int y0=Math.max(p.y(),0),y1=Math.min(p.y()+PATCH,v.width());
        int z0=Math.max(p.z(),0),z1=Math.min(p.z()+PZ,DEPTH);
        if(x1<=x0 || y1<=y0 || z1<=z0) return false;
        int real=(x1-x0)*(y1-y0)*(z1-z0),shared=0;
        for(Pos q:val) {
            shared+=overlap(x0,x1,q.x(),q.x()+PATCH)*overlap(y0,y1,q.y(),q.y()+PATCH)*overlap(z0,z1,q.z(),q.z()+PZ);
            if(shared*10>real) return false;
        }
        return true;
    }
    static int jitterRecovered(Geometry geo, Counts base) {
        Volume v=geo.c.volume;
        BitSet held=new BitSet(), recovered=new BitSet(), visible=new BitSet();
        List<Pos> val=new ArrayList<>(),train=new ArrayList<>();
        for(int i=0;i<geo.plan.windows().size();i++) {
            Window w=geo.plan.windows().get(i);
            Pos p=geo.origin(w);
            if(geo.plan.val()[i]) {
                val.add(p);
                for(int id:w.ids()) held.set(id);
            } else train.add(p);
        }
        Random rng=new Random(381413L+v.seed());
        for(Pos anchor:train) for(int visit=0;visit<20;visit++) {
            for(int attempt=0;attempt<16;attempt++) {
                Pos p=new Pos(anchor.x()+rng.nextInt(103)-51,anchor.y()+rng.nextInt(103)-51,
                              anchor.z()+rng.nextInt(13)-6);
                if(!permitted(v,p,val)) continue;
                visible.clear();
                int n=geo.c.nearby(p,R);
                for(int j=0;j<n;j++) {
                    int id=geo.c.scratch[j];
                    if(!held.get(id) && hits(v.objects().get(id).center(),p,PATCH,PATCH,PZ)) visible.set(id);
                }
                if(visible.isEmpty() && visit!=19) continue;
                for(int id=visible.nextSetBit(0);id>=0;id=visible.nextSetBit(id+1))
                    if(base.status[id]==0) recovered.set(id);
                break;
            }
            // After 16 rejected draws the original anchor adds no initially outside IDs.
        }
        return recovered.cardinality();
    }

    static void run(Volume v,String method,boolean swap,PrintWriter out) {
        Counts original=null;
        for(String mode:List.of("earlier","margin","padded")) {
            boolean earlier=mode.equals("earlier");
            long start=System.nanoTime();
            Candidates c=earlier ? new Candidates(v) : new ThreeDimensionalCandidates(v,mode.equals("padded"));
            c.generate(method);
            long mid=System.nanoTime();
            Plan plan=earlier ? choose(c,method,swap) : choose3D((ThreeDimensionalCandidates)c,method,swap);
            long end=System.nanoTime();
            Geometry geo=new Geometry(c,plan);
            Counts counts=coverage(v,geo,earlier);
            if(earlier) original=counts;
            int recovered=0,lost=0;
            for(int i=0;i<counts.status.length;i++) {
                if(original.status[i]==0 && counts.status[i]>0) recovered++;
                if(original.status[i]>0 && counts.status[i]==0) lost++;
            }
            if(original.outside-recovered+lost!=counts.outside) throw new AssertionError("Unpaired IDs");
            if(out==null) continue;
            int jitter=method.equals("H") && swap ? jitterRecovered(geo,counts) : -1;
            out.printf(Locale.ROOT,"%d,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f,%.4f,%.4f%n",
                    2*R,method+(swap?"-swap":"-greedy"),mode,v.family(),v.width(),v.seed(),v.objects().size(),
                    v.optimum(),c.seen.size(),c.pool.size(),plan.windows().size(),plan.windows().size()-plan.valCount(),
                    plan.valCount(),counts.whole,counts.partial,counts.outside,recovered,lost,jitter,counts.padded,
                    counts.zSeparatedPairs,plan.swaps(),(mid-start)/1e6,(end-mid)/1e6,(end-start)/1e6);
        }
    }
    static void paddingChecks() {
        Axis z=new Axis(50,32,34,true);
        if(z.gridStart!=-8 || z.gridStart+34!=26 || z.coverStart!=-7 || z.coverStart+32!=25)
            throw new AssertionError("Expected 24+24 real slices with two facing margins");
        // Optimizing in Z must allow exactly two disjoint layers here.
        Volume v=new Volume("two-layers",4096,0,List.of(new Object3(new Pos(128,128,8),false),
                                                       new Object3(new Pos(128,128,42),false)),0);
        var c=new ThreeDimensionalCandidates(v,true);
        c.offer(new Pos(0,0,-8),0); c.offer(new Pos(0,0,26),0); c.offer(new Pos(0,0,9),-1);
        var plan=choose3D(c,"H",true);
        var counts=coverage(v,new Geometry(c,plan),false);
        if(plan.windows().size()!=2 || counts.whole!=2 || counts.zSeparatedPairs!=1)
            throw new AssertionError("Two real annotations on the same XY column must count twice");
    }
    public static void main(String[] args) throws Exception {
        if(args.length!=3 || !Arrays.asList(METHODS).contains(args[0]) || !Set.of("swap","greedy").contains(args[1]))
            throw new IllegalArgumentException("METHOD greedy|swap RAW_DIR");
        String method=args[0],name=method+"-"+args[1];
        boolean swap=args[1].equals("swap");
        paddingChecks();
        for(int seed=101;seed<=103;seed++) {
            run(knownVolume(4096,16,seed),method,swap,null);
            run(makeVolume(10000,256,seed),method,swap,null);
            run(makeVolume(4096,0,seed),method,swap,null);
        }
        Path raw=Files.createDirectories(Path.of(args[2]));
        try(var writer=new PrintWriter(Files.newBufferedWriter(raw.resolve((2*R)+"-"+name+".csv")))) {
            writer.println("diameter,variant,mode,family,width,seed,objects,oldOptimum,unique,eligible,windows,train,val,whole,partial,outside,recovered,lost,jitterRecovered,paddedWindows,zSeparatedPairs,swaps,genMs,selectMs,totalMs");
            for(int seed=0;seed<20;seed++) {
                for(int width:new int[]{4096,10000}) {
                    for(int n=14;n<=21;n++) run(knownVolume(width,n,seed),method,swap,writer);
                    for(int side:new int[]{512,256}) run(makeVolume(width,side,seed),method,swap,writer);
                }
                run(makeVolume(4096,0,seed),method,swap,writer);
            }
            if(writer.checkError()) throw new IOException("Writing "+name);
        }
        System.out.println((2*R)+" "+name+" complete");
    }
}

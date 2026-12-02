import java.io.*;
import java.nio.file.*;
import java.util.*;

/** Counts supervised foreground on the native pixel grid without allocating a dense slide. */
public class ForegroundBenchmark extends PaddedBenchmark {
    record Bounds(int x0, int x1, int y0, int y1, int z0, int z1) {
        int size() {
            return Math.max(0,x1-x0)*Math.max(0,y1-y0)*Math.max(0,z1-z0);
        }
        Bounds intersect(Bounds b) {
            return new Bounds(Math.max(x0,b.x0),Math.min(x1,b.x1),Math.max(y0,b.y0),
                    Math.min(y1,b.y1),Math.max(z0,b.z0),Math.min(z1,b.z1));
        }
    }

    static class Shape {
        final double radius;
        final boolean plane;
        final int side, reach, lowZ, depth, volume, extentXY, extentZ;
        final short[][] slices;
        Shape(double radius,boolean plane) {
            this.radius=radius; this.plane=plane;
            reach=(int)Math.ceil(radius);
            side=2*reach;
            lowZ=plane?0:-(int)Math.ceil(radius/8);
            depth=plane?1:-2*lowZ;
            slices=new short[depth][(side+1)*(side+1)];
            int total=0, xyExtent=0, zExtent=0;
            for(int k=0;k<depth;k++) {
                short[] prefix=slices[k];
                for(int y=0;y<side;y++) {
                    int row=0;
                    for(int x=0;x<side;x++) {
                        if(pixel(x-reach,y-reach,k+lowZ)) {
                            row++;
                            xyExtent=Math.max(xyExtent,x-reach+1);
                            zExtent=Math.max(zExtent,k+lowZ+1);
                        }
                        int at=(y+1)*(side+1)+x+1;
                        prefix[at]=(short)(prefix[at-side-1]+row);
                    }
                }
                total+=prefix[prefix.length-1];
            }
            volume=total; extentXY=xyExtent; extentZ=zExtent;
        }
        boolean pixel(int x,int y,int z) {
            double dx=x+0.5,dy=y+0.5,dz=plane?0:8*(z+0.5);
            return dx*dx+dy*dy+dz*dz<=radius*radius;
        }
        boolean inside(Pos a,Bounds b) {
            return a.x()-extentXY>=b.x0 && a.x()+extentXY<=b.x1 &&
                   a.y()-extentXY>=b.y0 && a.y()+extentXY<=b.y1 &&
                   (plane || (a.z()-extentZ>=b.z0 && a.z()+extentZ<=b.z1));
        }
        boolean touches(Pos a,Bounds b) {
            if(b.size()==0) return false;
            int x=Math.max(b.x0,Math.min(a.x(),b.x1-1));
            int y=Math.max(b.y0,Math.min(a.y(),b.y1-1));
            int z=Math.max(b.z0,Math.min(a.z(),b.z1-1));
            return pixel(x-a.x(),y-a.y(),z-a.z());
        }
        int count(Pos a,Bounds b) {
            if(!touches(a,b)) return 0;
            if(inside(a,b)) return volume;
            int x0=clamp(b.x0-a.x()+reach,side),x1=clamp(b.x1-a.x()+reach,side);
            int y0=clamp(b.y0-a.y()+reach,side)*(side+1),y1=clamp(b.y1-a.y()+reach,side)*(side+1);
            int z0=plane?0:clamp(b.z0-a.z()-lowZ,depth),z1=plane?1:clamp(b.z1-a.z()-lowZ,depth);
            int n=0;
            for(int k=z0;k<z1;k++) {
                short[] slice=slices[k];
                n+=slice[y1+x1]-slice[y1+x0]-slice[y0+x1]+slice[y0+x0];
            }
            return n;
        }
    }
    static class Input {
        final Volume v;
        final boolean plane;
        final Shape[] shapes;
        final Pos[] centers;
        final Bounds image;
        final String profile;
        Input(Volume volume,boolean planar,String profile) {
            v=volume; plane=planar; this.profile=profile;
            image=new Bounds(0,v.width(),0,v.width(),0,plane?1:DEPTH);
            centers=v.objects().stream().map(Object3::center).toArray(Pos[]::new);
            shapes=new Shape[centers.length];
            long seed=(((long)v.seed()*100003+v.width())*31+v.family().hashCode())*31+(plane?2:3);
            SplittableRandom sizes=new SplittableRandom(seed);
            Shape fixed=profile.equals("uniform")?null:new Shape(Integer.parseInt(profile),plane);
            for(int i=0;i<shapes.length;i++)
                shapes[i]=fixed!=null?fixed:new Shape(sizes.nextDouble(8,16),plane);
        }
        Bounds box(Pos p) {
            return new Bounds(p.x(),p.x()+PATCH,p.y(),p.y()+PATCH,p.z(),p.z()+(plane?1:PZ));
        }
    }

    // Maintain each candidate's current blocking count during the same deterministic local search.
    static class BinLists {
        final int[][] members;
        BinLists(Positions p) {
            int[] n=new int[p.columns*p.columns*p.layers];
            for(int bin:p.bin) n[bin]++;
            members=new int[n.length][];
            for(int i=0;i<n.length;i++) members[i]=new int[n[i]];
            Arrays.fill(n,0);
            for(int i=0;i<p.bin.length;i++) members[p.bin[i]][n[p.bin[i]]++]=i;
        }
    }
    static class IndexedPacking extends Packing {
        final int[] counts, xor;
        final BinLists bins;
        IndexedPacking(Positions p,BinLists bins) {
            super(p); this.bins=bins;
            counts=new int[p.x.length]; xor=new int[p.x.length];
        }
        @Override int blocker(int i) { return counts[i]==0?-1:counts[i]==1?xor[i]:-2; }
        void update(int i,int delta) {
            int col=p.columns, bin=p.bin[i];
            int x=bin%col,y=bin/col%col,z=bin/(col*col);
            for(int k=Math.max(0,z-1);k<=Math.min(p.layers-1,z+1);k++)
                for(int j=Math.max(0,y-1);j<=Math.min(col-1,y+1);j++)
                    for(int h=Math.max(0,x-1);h<=Math.min(col-1,x+1);h++)
                        for(int other:bins.members[(k*col+j)*col+h]) if(p.overlaps(i,other)) {
                            counts[other]+=delta; xor[other]^=i;
                        }
        }
        @Override void add(int i) { super.add(i); update(i,1); }
        @Override void remove(int i) { super.remove(i); update(i,-1); }
    }

    static class Masks extends ThreeDimensionalCandidates {
        final Input input;
        Positions indexOwner;
        BinLists binLists;
        Masks(Input input) { super(input.v,true); this.input=input; }
        @Override int phases() { return input.plane?4:8; }
        @Override boolean onCover(int x,int y,int k) {
            return xy.onCover(x) && xy.onCover(y) && (input.plane || z.onCover(k));
        }
        @Override Packing packing(Positions p) {
            if(indexOwner!=p) { indexOwner=p; binLists=new BinLists(p); }
            return new IndexedPacking(p,binLists);
        }
        @Override boolean[] split(List<Window> selected) {
            int n=selected.size(),want=target(n);
            int[] order=new int[n];
            for(int i=0;i<n;i++) order[i]=i;
            Random rng=new Random(0x5EEDL+volume.seed());
            boolean[] val=new boolean[n];
            for(int i=0;i<want;i++) {
                int j=i+rng.nextInt(n-i);
                int pick=order[j]; order[j]=order[i]; val[pick]=true;
            }
            return val;
        }
        @Override void offer(Pos p,int grid) {
            if(input.plane) p=new Pos(p.x(),p.y(),0);
            if(!seen.add(p)) return;
            Bounds box=input.box(p);
            int n=nearby(p,PLACEMENT_RADIUS),used=0,whole=0;
            for(int i=0;i<n;i++) {
                int id=scratch[i];
                Shape s=input.shapes[id];
                if(!s.touches(input.centers[id],box)) continue;
                scratch[used++]=id;
                if(s.inside(input.centers[id],box)) whole++;
            }
            if(used==0) return;
            Window w=new Window(new Point(p.x(),p.y()),whole,0,Arrays.copyOf(scratch,used),grid);
            pool.add(w); zOrigins.put(w,p.z());
        }
        @Override void addGrids(String method) {
            if(!input.plane) { super.addGrids(method); return; }
            int count=method.equals("F")?1:4;
            for(int g=0;g<count;g++)
                for(int y=xy.phase((g/2)%2);y<=xy.max;y+=STEP)
                    for(int x=xy.phase(g%2);x<=xy.max;x+=STEP) offer(new Pos(x,y,0),g);
            if(count==1) return;
            for(int j=0;j<xy.coverCount;j++) for(int i=0;i<xy.coverCount;i++)
                offer(new Pos(xy.coverStart+i*PATCH,xy.coverStart+j*PATCH,0),4);
            if(Set.of("E","K","H").contains(method)) {
                int[] coords=xy.edgeGrid();
                for(int y:coords) for(int x:coords) if(xy.edge(x)||xy.edge(y)) offer(new Pos(x,y,0),-1);
            }
        }
        @Override Pos centered(int x,int y,int k) {
            Pos p=super.centered(x,y,k);
            return input.plane?new Pos(p.x(),p.y(),0):p;
        }
        @Override void seed(int id,String method) {
            Pos a=input.centers[id],p=centered(a.x(),a.y(),a.z());
            Shape s=input.shapes[id];
            offer(p,-1);
            if(method.equals("C") || method.equals("D")) {
                int xmin=a.x()-s.extentXY,xmax=a.x()+s.extentXY,ymin=a.y()-s.extentXY,ymax=a.y()+s.extentXY;
                int zmin=a.z()-s.extentZ,zmax=a.z()+s.extentZ;
                Bounds box=input.box(p);
                int n=nearby(p,0);
                for(int i=0;i<n;i++) {
                    int other=scratch[i];
                    Pos b=input.centers[other]; Shape t=input.shapes[other];
                    if(b.x()<box.x0 || b.x()>=box.x1 || b.y()<box.y0 || b.y()>=box.y1 ||
                            b.z()<box.z0 || b.z()>=box.z1) continue;
                    xmin=Math.min(xmin,b.x()-t.extentXY); xmax=Math.max(xmax,b.x()+t.extentXY);
                    ymin=Math.min(ymin,b.y()-t.extentXY); ymax=Math.max(ymax,b.y()+t.extentXY);
                    zmin=Math.min(zmin,b.z()-t.extentZ); zmax=Math.max(zmax,b.z()+t.extentZ);
                }
                if(xmax-xmin<=PATCH && ymax-ymin<=PATCH && (input.plane || zmax-zmin<=PZ))
                    offer(centered((xmin+xmax)/2,(ymin+ymax)/2,(zmin+zmax)/2),-1);
            } else if(method.equals("H")) {
                int xyOffset=PATCH/2-s.extentXY,zOffset=PZ/2-s.extentZ;
                for(int dz:input.plane?new int[]{0}:new int[]{-zOffset,zOffset})
                    for(int dy:new int[]{-xyOffset,xyOffset}) for(int dx:new int[]{-xyOffset,xyOffset})
                        offer(centered(a.x()+dx,a.y()+dy,a.z()+dz),-1);
            }
        }
        int foreground(Bounds box) {
            if(box.size()==0) return 0;
            int n=nearby(new Pos(box.x0,box.y0,box.z0),PLACEMENT_RADIUS);
            int area=0;
            for(int i=0;i<n;i++) {
                int id=scratch[i];
                area+=input.shapes[id].count(input.centers[id],box);
            }
            return area;
        }
    }

    record Sample(int foreground,int support) {
        void write(DataOutputStream out) throws IOException {
            if(support<=0 || foreground<0 || foreground>support) throw new AssertionError("Invalid training mask");
            out.writeInt(foreground); out.writeInt(support);
        }
    }
    static class Measurement {
        final Masks c;
        final List<Bounds> train=new ArrayList<>(),val=new ArrayList<>();
        final BitSet visible=new BitSet(),whole=new BitSet(),recovered=new BitSet();
        final BitSet trainIds=new BitSet(),valIds=new BitSet();
        int draws,emptyDraws,fallbacks;
        Measurement(Masks c,Plan plan) {
            this.c=c;
            List<Bounds> all=new ArrayList<>();
            for(int i=0;i<plan.windows().size();i++) {
                Window w=plan.windows().get(i);
                Pos p=new Pos(w.origin().x(),w.origin().y(),c.zOrigins.get(w));
                Bounds box=c.input.box(p);
                (plan.val()[i]?val:train).add(box);
                for(Bounds q:all) {
                    if(Math.abs(q.x0-box.x0)<STEP && Math.abs(q.y0-box.y0)<STEP &&
                            Math.abs(q.z0-box.z0)<ZSTEP) throw new AssertionError("Overlapping buffered cores");
                }
                all.add(box);
                int full=0;
                for(int id:w.ids()) {
                    Shape s=c.input.shapes[id]; Pos a=c.input.centers[id];
                    if(!s.touches(a,box)) throw new AssertionError("Bad visibility");
                    visible.set(id);
                    (plan.val()[i]?valIds:trainIds).set(id);
                    if(s.inside(a,box)) { whole.set(id); full++; }
                }
                if(full!=w.whole()) throw new AssertionError("Bad whole count");
            }
            if(val.size()!=target(plan.windows().size()) || whole.cardinality()!=plan.coverage())
                throw new AssertionError("Split or coverage mismatch");
        }
        void writeCores(DataOutputStream out,List<Bounds> cores) throws IOException {
            for(Bounds core:cores) {
                Bounds real=core.intersect(c.input.image);
                int fg=c.foreground(real);
                if(fg==0) throw new AssertionError("Selected empty core");
                new Sample(fg,real.size()).write(out);
            }
        }
        Sample translated(Bounds real) {
            int size=real.size(),shared=0,heldForeground=0;
            if(size==0) return null;
            for(Bounds held:val) {
                if(held.x1<=real.x0 || held.x0>=real.x1 || held.y1<=real.y0 || held.y0>=real.y1 ||
                        held.z1<=real.z0 || held.z0>=real.z1) continue;
                Bounds intersection=real.intersect(held);
                shared+=intersection.size();
                if(10*shared>size) return null;
                heldForeground+=c.foreground(intersection);
            }
            return new Sample(c.foreground(real)-heldForeground,size-shared);
        }
        void trackNewObjects(Bounds real) {
            int n=c.nearby(new Pos(real.x0,real.y0,real.z0),PLACEMENT_RADIUS);
            for(int i=0;i<n;i++) {
                int id=c.scratch[i];
                // An initially outside object has no pixel in any fixed validation core.
                if(!visible.get(id) && c.input.shapes[id].touches(c.input.centers[id],real)) recovered.set(id);
            }
        }
        void observe(Bounds real,Sample sample) {}
        void augment(DataOutputStream out) throws IOException {
            Random rng=new Random(381413L+c.volume.seed());
            for(int i=0;i<train.size();i++) {
                Bounds anchor=train.get(i);
                for(int visit=0;visit<20;visit++) {
                    Sample accepted=null;
                    Bounds acceptedBounds=null;
                    for(int attempt=0;attempt<16;attempt++) {
                        int x=anchor.x0+rng.nextInt(103)-51,y=anchor.y0+rng.nextInt(103)-51;
                        int z=c.input.plane?0:anchor.z0+rng.nextInt(13)-6;
                        Bounds real=c.input.box(new Pos(x,y,z)).intersect(c.input.image);
                        Sample s=translated(real);
                        if(s==null || s.foreground==0 && (i+visit)%20!=19) continue;
                        accepted=s;
                        acceptedBounds=real;
                        if(s.foreground>0) trackNewObjects(real);
                        break;
                    }
                    if(accepted==null) {
                        Bounds real=anchor.intersect(c.input.image);
                        accepted=new Sample(c.foreground(real),real.size());
                        acceptedBounds=real;
                        fallbacks++;
                    }
                    observe(acceptedBounds,accepted);
                    accepted.write(out); draws++;
                    if(accepted.foreground==0) emptyDraws++;
                }
            }
            if(emptyDraws*20>draws) throw new AssertionError("Empty draw quota");
        }
    }
    static class WholeCellAudit extends Measurement {
        int positiveLow,withWhole;
        WholeCellAudit(Masks c,Plan plan) { super(c,plan); }
        @Override void observe(Bounds real,Sample sample) {
            if(sample.foreground<=0 || 1000L*sample.foreground>=sample.support) return;
            positiveLow++;
            int n=c.nearby(new Pos(real.x0,real.y0,real.z0),PLACEMENT_RADIUS);
            for(int i=0;i<n;i++) {
                int id=c.scratch[i]; Shape shape=c.input.shapes[id]; Pos cell=c.input.centers[id];
                if(!shape.inside(cell,real)) continue;
                boolean held=false;
                for(Bounds validation:val) if(shape.touches(cell,validation)) { held=true; break; }
                if(!held) { withWhole++; return; }
            }
        }
    }
    static void audit(Input input,PrintWriter rows,DataOutputStream sink) throws IOException {
        Masks c=new Masks(input);
        c.generate("H");
        WholeCellAudit audit=new WholeCellAudit(c,choose3D(c,"H",true));
        audit.augment(sink);
        rows.printf(Locale.ROOT,"%d,%s,%d,%d,%d,%d,%d,%d%n",input.plane?2:3,input.v.family(),
                input.v.width(),input.v.seed(),audit.draws,audit.emptyDraws,audit.positiveLow,audit.withWhole);
    }
    static void wholeCellAudit(Path dest) throws IOException {
        try(var rows=new PrintWriter(Files.newBufferedWriter(dest));
            var sink=new DataOutputStream(OutputStream.nullOutputStream())) {
            rows.println("dim,family,width,seed,draws,empty,positive_below_0.1pct,below_with_whole_cell");
            for(boolean plane:new boolean[]{true,false}) for(int seed=0;seed<20;seed++) {
                for(int width:new int[]{4096,10000}) {
                    for(int n=14;n<=21;n++) audit(fixture(plane,"uniform",width,seed,n,0),rows,sink);
                    for(int side:new int[]{512,256}) audit(fixture(plane,"uniform",width,seed,0,side),rows,sink);
                }
                audit(fixture(plane,"uniform",4096,seed,0,0),rows,sink);
            }
            if(rows.checkError()) throw new IOException("Writing "+dest);
        }
    }
    static Volume lift(Field f) {
        List<Object3> objects=new ArrayList<>();
        for(Disk d:f.disks()) objects.add(new Object3(new Pos(d.x(),d.y(),0),d.scattered()));
        return new Volume(f.family(),f.width(),f.seed(),objects,f.witnesses().size());
    }
    static Input fixture(boolean plane,String profile,int width,int seed,int known,int side) {
        Volume v;
        if(plane) {
            Field f=known>0?known(width,known,seed):side==0?uniform(seed):clustered(width,side,seed);
            v=lift(f);
        } else v=known>0?knownVolume(width,known,seed):makeVolume(width,side,seed);
        return new Input(v,plane,profile);
    }
    static void benchmark(Input input,PrintWriter rows,DataOutputStream samples) throws IOException {
        for(String method:METHODS) {
            long start=System.nanoTime();
            Masks c=new Masks(input);
            c.generate(method);
            long generation=System.nanoTime()-start;
            int selectors=method.equals("F")?1:2;
            for(int selector=0;selector<selectors;selector++) {
                boolean swap=selector==1;
                long t=System.nanoTime();
                Plan plan=choose3D(c,method,swap);
                long elapsed=generation+System.nanoTime()-t;
                Measurement m=new Measurement(c,plan);
                m.writeCores(samples,m.train);
                m.writeCores(samples,m.val);
                if(method.equals("H") && swap) m.augment(samples);
                BitSet both=(BitSet)m.trainIds.clone(); both.and(m.valIds);
                rows.printf(Locale.ROOT,"%d,%s,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.4f%n",
                        input.plane?2:3,input.profile,method+(swap?"-swap":"-greedy"),input.v.family(),
                        input.v.width(),input.v.seed(),input.centers.length,c.pool.size(),plan.windows().size(),
                        m.train.size(),m.val.size(),m.whole.cardinality(),input.centers.length-m.visible.cardinality(),
                        both.cardinality(),m.draws,m.emptyDraws,m.fallbacks,m.recovered.cardinality(),plan.swaps(),elapsed/1e6);
            }
        }
    }
    static void rasterChecks() {
        Random rng=new Random(47);
        Pos a=new Pos(32,32,8);
        for(boolean plane:new boolean[]{true,false}) for(double r:new double[]{8,9.4321,16,32}) {
            Shape s=new Shape(r,plane);
            for(int i=0;i<60;i++) {
                int x=rng.nextInt(66),y=rng.nextInt(66),z=plane?0:rng.nextInt(17);
                Bounds box=new Bounds(x,x+rng.nextInt(36)+1,y,y+rng.nextInt(36)+1,z,z+(plane?1:rng.nextInt(8)+1));
                int reference=0;
                for(int k=box.z0;k<box.z1;k++) for(int j=box.y0;j<box.y1;j++) for(int h=box.x0;h<box.x1;h++) {
                    double dx=h+.5-a.x(),dy=j+.5-a.y(),dz=plane?0:(k+.5-a.z())*8;
                    if(dx*dx+dy*dy+dz*dz<=r*r) reference++;
                }
                if(s.count(a,box)!=reference || s.touches(a,box)!=(reference>0)) throw new AssertionError("Raster check");
            }
        }
    }
    static void plannerChecks() {
        for(boolean planar:new boolean[]{true,false}) {
            Masks c=new Masks(fixture(planar,"uniform",4096,7,0,512));
            c.generate("H");
            c.pool.sort(ORDER.thenComparingInt(c.zOrigins::get));
            Positions positions=new Positions(c);
            Packing reference=new Packing(positions),indexed=c.packing(positions);
            reference.fill(); indexed.fill();
            if(!Arrays.equals(reference.selected,indexed.selected) || reference.improve()!=indexed.improve() ||
                    !Arrays.equals(reference.selected,indexed.selected)) throw new AssertionError("Indexed packing differs");

            var cells=List.of(new Object3(new Pos(248,128,planar?0:15),false));
            var masks=new Masks(new Input(new Volume("boundary",4096,0,cells,0),planar,"16"));
            var measurement=new Measurement(masks,new Plan(List.of(),new boolean[0],0,0,0));
            int depth=planar?1:PZ;
            measurement.val.add(new Bounds(248,504,0,256,0,depth));
            Sample sample=measurement.translated(new Bounds(0,256,0,256,0,depth));
            int foreground=0;
            for(int z=0;z<depth;z++) for(int y=0;y<256;y++) for(int x=0;x<248;x++) {
                double dx=x+.5-248,dy=y+.5-128,dz=planar?0:8*(z+.5-15);
                if(dx*dx+dy*dy+dz*dz<=16*16) foreground++;
            }
            if(foreground==0 || sample==null || sample.foreground!=foreground || sample.support!=248*256*depth)
                throw new AssertionError("Held-out part of an annotated cell");
            if(measurement.translated(new Bounds(50,306,0,256,0,depth))!=null)
                throw new AssertionError("Validation contact budget");
        }
    }
    public static void main(String[] args) throws Exception {
        if(args.length==2 && args[0].equals("--audit")) {
            wholeCellAudit(Path.of(args[1]));
            return;
        }
        if(args.length==1 && args[0].equals("--check")) {
            rasterChecks(); plannerChecks();
            System.out.println("Raster, train/validation boundary and packing checks passed.");
            return;
        }
        if(args.length!=3 || !Set.of("2","3").contains(args[0]) || !Set.of("32","16","uniform").contains(args[1]))
            throw new IllegalArgumentException("2|3 32|16|uniform output_directory");
        boolean plane=args[0].equals("2");
        String profile=args[1],prefix=args[0]+"-"+profile;
        Path dir=Files.createDirectories(Path.of(args[2]));
        rasterChecks();
        try(var rows=new PrintWriter(Files.newBufferedWriter(dir.resolve(prefix+".csv")));
            var samples=new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(dir.resolve(prefix+".bin")),262144))) {
            rows.println("dim,profile,variant,family,width,seed,objects,eligible,windows,train,val,whole,outside,sharedIDs,draws,empty,fallback,recovered,swaps,ms");
            for(int seed=0;seed<20;seed++) {
                for(int width:new int[]{4096,10000}) {
                    for(int n=14;n<=21;n++) benchmark(fixture(plane,profile,width,seed,n,0),rows,samples);
                    for(int side:new int[]{512,256}) benchmark(fixture(plane,profile,width,seed,0,side),rows,samples);
                }
                benchmark(fixture(plane,profile,4096,seed,0,0),rows,samples);
                rows.flush(); samples.flush();
                if(seed%5==4) System.out.printf("%s completed %d / 20 placements%n",prefix,seed+1);
            }
            if(rows.checkError()) throw new IOException("Writing "+prefix);
        }
    }
}

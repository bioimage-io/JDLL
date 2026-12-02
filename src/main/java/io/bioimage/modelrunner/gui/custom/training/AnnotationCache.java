package io.bioimage.modelrunner.gui.custom.training;

import com.google.gson.Gson;
import com.sun.jna.Native;
import com.sun.jna.NativeLibrary;
import com.sun.jna.Platform;
import com.sun.jna.Pointer;
import io.bioimage.modelrunner.tensor.shm.SharedMemoryArray;
import java.io.*;
import java.lang.management.ManagementFactory;
import java.nio.channels.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;
import static java.nio.file.LinkOption.NOFOLLOW_LINKS;

/** Job-owned RLE storage. A coordinator and any Python readers lease the same job. */
public final class AnnotationCache implements AutoCloseable {
    private static final String MARKER = ".jdll-roi-job";
    private static final Set<Path> LIVE = ConcurrentHashMap.newKeySet();
    private final List<SharedMemoryArray> segments = new ArrayList<>();
    private final Path directory;
    private final FileChannel lease;
    private long remaining;
    private boolean closed;

    @FunctionalInterface
    interface Encoder {
        void write(DataOutputStream out) throws IOException;
    }

    static long budget(long available) {
        return available <= 0 ? 16L << 20 : Math.min(512L << 20, available / 20);
    }

    public AnnotationCache(Path parent) throws IOException {
        this(parent, availableMemory(), true);
    }

    AnnotationCache(Path parent, long budget) throws IOException {
        this(parent, budget, false);
    }

    private AnnotationCache(Path parent, long bytes, boolean automatic) throws IOException {
        parent = parent.toAbsolutePath().normalize();
        Files.createDirectories(parent);
        recover(parent);
        remaining = automatic ? budget(bytes) : bytes;
        directory = Files.createDirectory(parent.resolve("job-" + UUID.randomUUID()));
        LIVE.add(directory);
        lease = FileChannel.open(directory.resolve(MARKER), StandardOpenOption.CREATE_NEW,
                StandardOpenOption.READ, StandardOpenOption.WRITE);
        try {
            lease.lock(0, 1, false);
            lease.write(StandardCharsets.UTF_8.encode(directory.getFileName().toString()), 8);
            if (automatic) Files.writeString(directory.resolve("image-cache-bytes"),
                    Long.toString(bytes < 0 ? 64L << 20 : Math.min(2L << 30, bytes / 10)));
        } catch (IOException | RuntimeException e) {
            lease.close();
            LIVE.remove(directory);
            throw e;
        }
    }

    public Path directory() { return directory; }

    private static long availableMemory() {
        java.lang.management.OperatingSystemMXBean bean = ManagementFactory.getOperatingSystemMXBean();
        if (Platform.isLinux()) {
            try {
                for (String line : Files.readAllLines(Paths.get("/proc/meminfo"))) {
                    if (!line.startsWith("MemAvailable:")) continue;
                    long available = Long.parseLong(line.split("\\s+")[1]) * 1024;
                    for (String[] pair : new String[][]{{"memory.max", "memory.current"},
                            {"memory/memory.limit_in_bytes","memory/memory.usage_in_bytes"}}) {
                        Path root = Paths.get("/sys/fs/cgroup");
                        try {
                            long limit = Long.parseLong(Files.readString(root.resolve(pair[0])).trim());
                            long used = Long.parseLong(Files.readString(root.resolve(pair[1])).trim());
                            available = Math.min(available, Math.max(0,limit-used));
                        } catch (NumberFormatException | IOException ignored) { /* unrestricted or a different controller */ }
                    }
                    return available;
                }
            } catch (NumberFormatException | IOException ignored) { /* use the JVM measurement */ }
        }
        if (bean instanceof com.sun.management.OperatingSystemMXBean)
            return ((com.sun.management.OperatingSystemMXBean) bean).getFreePhysicalMemorySize();
        return -1;
    }

    synchronized Path store(long size, long bookkeeping, Encoder encoder) throws IOException {
        if (closed) throw new IOException("Annotation cache is closed");
        long cost = Math.addExact(size, bookkeeping);
        if (cost > remaining) return null;
        if (Platform.isLinux() && Files.isDirectory(Paths.get("/dev/shm"))
                && Files.getFileStore(Paths.get("/dev/shm")).getUsableSpace() < size) return null;
        Path ref = directory.resolve("labels-" + UUID.randomUUID() + ".jref");
        String name = segmentName(ref);
        // The small descriptor makes an interrupted allocation discoverable on restart.
        Files.writeString(ref, new Gson().toJson(Map.of("name", name, "size", size)), StandardOpenOption.CREATE_NEW);
        SharedMemoryArray segment;
        try {
            segment = SharedMemoryArray.readOrCreate(Platform.isWindows() ? "Local\\" + name : "/" + name,
                    new long[]{size}, new net.imglib2.type.numeric.integer.UnsignedByteType(), false, false);
        } catch (RuntimeException | IOException unavailable) {
            Files.deleteIfExists(ref);
            return null;
        }
        try {
            Pointer pointer = segment.getPointer();
            try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(new OutputStream() {
                private long position;
                @Override public void write(int value) throws IOException {
                    if (position >= size) throw new EOFException("ROI index exceeded reserved storage");
                    pointer.setByte(position++, (byte) value);
                }
                @Override public void write(byte[] data, int start, int count) throws IOException {
                    if (position + count > size) throw new EOFException("ROI index exceeded reserved storage");
                    pointer.write(position, data, start, count);
                    position += count;
                }
            }))) {
                encoder.write(out);
                if (out.size() != size) throw new IOException("ROI index length differs from its reservation");
            }
        } catch (RuntimeException | IOException e) {
            segment.close();
            Files.deleteIfExists(ref);
            throw e;
        }
        segments.add(segment);
        remaining -= cost;
        return ref;
    }

    private static String segmentName(Path ref) {
        String key = ref.getParent().getFileName() + "/" + ref.getFileName();
        // POSIX shared memory names on macOS are limited to 31 bytes.
        return "jr" + UUID.nameUUIDFromBytes(key.getBytes(StandardCharsets.UTF_8))
                .toString().replace("-", "").substring(0, 24);
    }

    /** Scan only marked job directories immediately inside a generated annotation cache. */
    public static void recover(Path parent) throws IOException {
        if (!Files.isDirectory(parent, NOFOLLOW_LINKS)) return;
        try (DirectoryStream<Path> jobs = Files.newDirectoryStream(parent, "job-*")) {
            for (Path job : jobs) reclaim(job.toAbsolutePath().normalize());
        }
    }

    /** Called at training preparation, including when a new run has a different name. */
    public static void recoverFamily(Path modelFamily) {
        if (!Files.isDirectory(modelFamily, NOFOLLOW_LINKS)) return;
        try (DirectoryStream<Path> models = Files.newDirectoryStream(modelFamily)) {
            for (Path model : models)
                if (Files.isDirectory(model, NOFOLLOW_LINKS)) recover(model.resolve(".annotation_cache"));
        } catch (IOException ignored) { /* Busy or inaccessible caches are tried on the next run. */ }
    }

    private static void reclaim(Path job) {
        Path marker = job.resolve(MARKER);
        if (LIVE.contains(job) || !Files.isDirectory(job, NOFOLLOW_LINKS)
                || !Files.isRegularFile(marker, NOFOLLOW_LINKS)) return;
        String jobName = job.getFileName().toString();
        try {
            UUID.fromString(jobName.substring(4));
            try (FileChannel channel = FileChannel.open(marker, StandardOpenOption.READ, StandardOpenOption.WRITE);
                    FileLock claim = channel.tryLock(0, 2, false)) {
                if (claim == null) return;
                java.nio.ByteBuffer id = java.nio.ByteBuffer.allocate(64);
                channel.read(id, 8);
                id.flip();
                if (!jobName.equals(StandardCharsets.UTF_8.decode(id).toString())) return;
                try (DirectoryStream<Path> entries = Files.newDirectoryStream(job)) {
                    for (Path entry : entries) {
                        String name = entry.getFileName().toString();
                        if (name.equals("dataset") && Files.isDirectory(entry, NOFOLLOW_LINKS)) {
                            Files.deleteIfExists(entry.resolve("jdll-source-pairs.json"));
                            Files.deleteIfExists(entry.resolve("classes.json"));
                            Files.delete(entry);
                        } else if (name.equals("image-cache-bytes") && Files.isRegularFile(entry, NOFOLLOW_LINKS)) {
                            Files.delete(entry);
                        } else if (name.matches("labels-[0-9a-fA-F-]+\\.(jref|jroi|tmp)") && Files.isRegularFile(entry, NOFOLLOW_LINKS)) {
                            if (name.endsWith(".jref") && !Platform.isWindows()) unlinkSegment(segmentName(entry));
                            Files.delete(entry);
                        } else if (!entry.equals(marker)) return;
                    }
                }
                // Invalidate the marker while still holding the exclusive claim.
                channel.truncate(0);
            }
            Files.delete(marker);
            Files.delete(job);
        } catch (IOException | IllegalArgumentException | OverlappingFileLockException ignored) {
            // A live reader, read-only filesystem, or incomplete marker is left alone.
        }
    }

    private static void unlinkSegment(String name) throws IOException {
        com.sun.jna.Function unlink;
        try {
            unlink = NativeLibrary.getInstance(Platform.C_LIBRARY_NAME).getFunction("shm_unlink");
        } catch (UnsatisfiedLinkError legacyLinux) {
            unlink = NativeLibrary.getInstance("rt").getFunction("shm_unlink");
        }
        if (unlink.invokeInt(new Object[]{"/" + name}) != 0 && Native.getLastError() != 2)
            throw new IOException("Could not release shared ROI index " + name);
    }

    @Override public synchronized void close() throws IOException {
        if (closed) return;
        closed = true;
        try {
            for (SharedMemoryArray segment : segments) segment.close();
        } finally {
            segments.clear();
            lease.close();
            LIVE.remove(directory);
            reclaim(directory);
        }
    }
}

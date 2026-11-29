/*-
 * #%L
 * Use deep learning frameworks from Java in an agnostic and isolated way.
 * %%
 * Copyright (C) 2022 - 2026 Institut Pasteur and BioImage.IO developers.
 * %%
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * 
 *      http://www.apache.org/licenses/LICENSE-2.0
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * #L%
 */
package io.bioimage.modelrunner.model.python.envs;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Locale;
import java.util.Objects;

import org.apposed.appose.util.Environments;

import io.bioimage.modelrunner.system.PlatformDetection;

/**
 * Common helpers for rendering Pixi environment templates and resolving
 * platform-specific resources shipped inside the JDLL jar.
 */
public final class PixiEnvironmentResolver {

	public static final String FAMILY_PROPERTY = "jdll.python.environment";
	public static final String FAMILY_VARIABLE = "JDLL_PYTHON_ENVIRONMENT";

	private static final String DEFAULT_SELECTED_ENVIRONMENT = "default";
	private static final String JDLL_CACHE_DIR_NAME = "jdll";

	private PixiEnvironmentResolver() {
		// Utility class.
	}

	/** Set the property or environment variable to legacy to retain the BiaPy stack. */
	public static boolean useLegacy() {
		String family = System.getProperty(FAMILY_PROPERTY);
		if (family == null || family.trim().isEmpty()) family = System.getenv(FAMILY_VARIABLE);
		if (family == null || family.trim().isEmpty() || "slim".equalsIgnoreCase(family.trim())) return false;
		if ("legacy".equalsIgnoreCase(family.trim())) return true;
		throw new IllegalArgumentException(FAMILY_PROPERTY + " must be slim or legacy, not " + family);
	}

	/** Select native Apple Silicon workers even when the Java host uses Rosetta. */
	public static String currentPytorchPlatform() {
		if (PlatformDetection.isMacOS() && PlatformDetection.isUsingRosseta()) return "osx-arm64";
		return currentPixiPlatform();
	}

	/** Resolve host compatibility once for all shared PyTorch backends. */
	public static PixiEnvironmentSpec pytorchForCurrentPlatform(String cuda) {
		String platform = currentPytorchPlatform();
		String profile = "default";
		if ("osx-64".equals(platform)) {
			io.bioimage.modelrunner.system.Version version = PlatformDetection.getOSVersion();
			profile = intelMacProfile(version.getMajor(), version.getMinor());
		}
		return pytorch(platform, cuda, profile);
	}

	static String intelMacProfile(int major, int minor) {
		if (major < 10 || (major == 10 && minor < 15)) {
			throw new UnsupportedOperationException("JDLL's shared Intel Mac environment requires macOS 10.15 or newer; found "
					+ major + "." + minor);
		}
		if (major == 10 && minor == 15) return "macos-catalina";
		// Some older JVMs report macOS 11+ as 10.16; use the compatible Big Sur stack.
		if (major == 10 || major == 11) return "macos-big-sur";
		return "default";
	}

	/** Profiles describe host OS compatibility, never the selected model. */
	public static PixiEnvironmentSpec pytorch(String platform, String cuda, String profile) {
		if (!"default".equals(profile)
				&& !("osx-64".equals(platform)
						&& ("macos-big-sur".equals(profile) || "macos-catalina".equals(profile)))) {
			throw new IllegalArgumentException("Unknown JDLL PyTorch host profile: " + profile);
		}
		String suffix;
		switch (platform) {
			case "linux-64": suffix = "lin-x86-" + (cuda == null ? "no-cuda" : "cuda"); break;
			case "win-64": suffix = "win-x86-" + (cuda == null ? "no-cuda" : "cuda"); break;
			case "osx-arm64": suffix = "mac-arm"; break;
			case "osx-64": suffix = "mac-x86"; break;
			default: throw new UnsupportedOperationException("Unsupported JDLL PyTorch platform: " + platform);
		}
		boolean hasCuda = suffix.endsWith("-cuda") && !suffix.endsWith("-no-cuda");
		if (hasCuda && !"11.8".equals(cuda) && !"12.1".equals(cuda) && !"12.4".equals(cuda)) {
			throw new IllegalArgumentException("Unsupported PyTorch CUDA wheel version: " + cuda);
		}
		String name = "jdll-" + suffix + (hasCuda ? "-" + cuda.replace(".", "") : "");
		if (!"default".equals(profile)) name += "-" + profile;
		String resourceSuffix = suffix;
		if (!"default".equals(profile)) resourceSuffix += "-" + profile.substring("macos-".length());
		String template = readClasspathResourceAsString("tomls/jdll-pixi-" + resourceSuffix + ".toml");
		String compact = hasCuda ? cuda.replace(".", "") : "";
		String features = "[\"runtime\", \"pytorch\", \"core\"]";
		String manifest = hasCuda ? String.format(Locale.ROOT, template, name, compact, compact, features)
				: String.format(Locale.ROOT, template, name, features);
		return new PixiEnvironmentSpec(DEFAULT_SELECTED_ENVIRONMENT, manifest,
				new File(Environments.apposeEnvsDir(), name), new ArrayList<String>());
	}

	/**
	 * Renders a classpath Pixi template using {@link String#format(Locale, String, Object...)}.
	 *
	 * @param environmentDirectoryName the environment directory name.
	 * @param tomlResource the toml resource.
	 * @param args command-line arguments.
	 * @return the created pixi environment spec.
	 */
	public static PixiEnvironmentSpec fromTemplate(String environmentDirectoryName,
			String tomlResource, Object... args) {
		String pixiTomlContent = String.format(Locale.ROOT, readClasspathResourceAsString(tomlResource), environmentDirectoryName, args);
		File environmentDirectory = new File(Environments.apposeEnvsDir(), environmentDirectoryName);
		return new PixiEnvironmentSpec(DEFAULT_SELECTED_ENVIRONMENT, pixiTomlContent,
				environmentDirectory, new ArrayList<String>());
	}

	/**
	 * Caches a classpath resource under the user JDLL cache directory.
	 *
	 * @param resourcePath the resource path.
	 * @param cacheSubdirName the cache subdir name.
	 * @return the resulting file.
	 */
	public static File cacheClasspathResource(String resourcePath, String cacheSubdirName) {
		Objects.requireNonNull(resourcePath, "resourcePath");
		Objects.requireNonNull(cacheSubdirName, "cacheSubdirName");

		File cacheDir = new File(userCacheDir(JDLL_CACHE_DIR_NAME), cacheSubdirName);
        if (!cacheDir.isDirectory() && !cacheDir.mkdirs() && !cacheDir.isDirectory()) {
			throw new RuntimeException("Could not create cache directory: " + cacheDir.getAbsolutePath());
		}
		try (InputStream is = PixiEnvironmentResolver.class.getClassLoader().getResourceAsStream(resourcePath)) {
			if (is == null) {
				throw new RuntimeException("Required resource not found on classpath: " + resourcePath);
			}
			byte[] content = readAllBytesJava8(is);
			String fileName = resourcePath.substring(resourcePath.lastIndexOf('/') + 1);
			File contentCacheDir = new File(cacheDir, sha256Hex(content).substring(0, 12));
            if (!contentCacheDir.isDirectory()
                    && !contentCacheDir.mkdirs()
                    && !contentCacheDir.isDirectory()) {
				throw new RuntimeException("Could not create cache directory: " + contentCacheDir.getAbsolutePath());
			}
			File cachedFile = new File(contentCacheDir, fileName);
			if (cachedFile.isFile() && cachedFile.length() == content.length) {
				return cachedFile;
			}
            java.nio.file.Path stage =
                    Files.createTempFile(contentCacheDir.toPath(), ".resource-", ".tmp");
            try {
                Files.write(stage, content);
                try {
                    Files.move(
                            stage,
                            cachedFile.toPath(),
                            java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                            java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                } catch (java.nio.file.AtomicMoveNotSupportedException unavailable) {
                    Files.move(
                            stage,
                            cachedFile.toPath(),
                            java.nio.file.StandardCopyOption.REPLACE_EXISTING);
                }
            } finally {
                Files.deleteIfExists(stage);
            }
			return cachedFile;
		} catch (IOException e) {
			throw new RuntimeException("Could not cache classpath resource: " + resourcePath, e);
		}
    }

    /**
     * Use immutable, local wheel paths so a new installation runs the readers shipped with this
     * JAR.
     */
    static String resolveBundledWheels(String manifest) {
        if (!manifest.contains("@jdll-wheel/")) return manifest;
        java.util.regex.Matcher wheels =
                java.util.regex.Pattern.compile("\"@jdll-wheel/([a-zA-Z0-9_.-]+\\.whl)\"")
                        .matcher(manifest);
        StringBuffer resolved = new StringBuffer();
        while (wheels.find()) {
            File file = cacheClasspathResource("python/wheels/" + wheels.group(1), "wheels");
            String path =
                    new com.google.gson.Gson()
                            .toJson(file.getAbsolutePath().replace(File.separatorChar, '/'));
            wheels.appendReplacement(resolved, java.util.regex.Matcher.quoteReplacement(path));
        }
        return wheels.appendTail(resolved).toString();
	}

	private static String sha256Hex(byte[] content) {
		try {
			MessageDigest digest = MessageDigest.getInstance("SHA-256");
			byte[] hash = digest.digest(content);
			StringBuilder hex = new StringBuilder(hash.length * 2);
			for (byte b : hash) {
				hex.append(String.format(Locale.ROOT, "%02x", b & 0xff));
			}
			return hex.toString();
		} catch (NoSuchAlgorithmException e) {
			throw new RuntimeException("SHA-256 is not available.", e);
		}
	}

	/**
	 * Reads a classpath resource as UTF-8 text.
	 *
	 * @param resourcePath the resource path.
	 * @return the resulting string.
	 */
	public static String readClasspathResourceAsString(String resourcePath) {
		Objects.requireNonNull(resourcePath, "resourcePath");
		try (InputStream is = PixiEnvironmentResolver.class.getClassLoader().getResourceAsStream(resourcePath)) {
			if (is == null) {
				throw new RuntimeException("Required resource not found on classpath: " + resourcePath);
			}
			return new String(readAllBytesJava8(is), StandardCharsets.UTF_8);
		} catch (IOException e) {
			throw new RuntimeException("Failed to read classpath resource: " + resourcePath, e);
		}
	}

	/**
	 * Selects one resource path for the current OS and architecture.
	 *
	 * @param linuxX86 the linux x86.
	 * @param linuxArm the linux arm.
	 * @param macX86 the mac x86.
	 * @param macArm the mac arm.
	 * @param winX86 the win x86.
	 * @param description the description.
	 * @return the resulting string.
	 */
	public static String selectResourceByCurrentPlatform(String linuxX86, String linuxArm,
			String macX86, String macArm, String winX86, String description) {
		String arch = PlatformDetection.getArch();
		if (PlatformDetection.isLinux()) {
			if (PlatformDetection.ARCH_X86_64.equals(arch)) {
				return linuxX86;
			}
			if (PlatformDetection.ARCH_ARM64.equals(arch) || PlatformDetection.ARCH_AARCH64.equals(arch)) {
				return linuxArm;
			}
		} else if (PlatformDetection.isMacOS()) {
			if (PlatformDetection.ARCH_X86_64.equals(arch) || PlatformDetection.isUsingRosseta()) {
				return macX86;
			}
			if (PlatformDetection.ARCH_ARM64.equals(arch) || PlatformDetection.ARCH_AARCH64.equals(arch)) {
				return macArm;
			}
		} else if (PlatformDetection.isWindows() && PlatformDetection.ARCH_X86_64.equals(arch)) {
			return winX86;
		}
		throw new RuntimeException("Unsupported platform for " + description + ": "
				+ PlatformDetection.getOs() + "-" + arch);
	}

	/**
	 * @return current Pixi platform string.
	 */
	public static String currentPixiPlatform() {
		String arch = PlatformDetection.getArch();
		if (PlatformDetection.isLinux()) {
			if (PlatformDetection.ARCH_X86_64.equals(arch)) {
				return "linux-64";
			}
			if (PlatformDetection.ARCH_ARM64.equals(arch) || PlatformDetection.ARCH_AARCH64.equals(arch)) {
				return "linux-aarch64";
			}
		} else if (PlatformDetection.isMacOS()) {
			if ((PlatformDetection.ARCH_ARM64.equals(arch)
					|| PlatformDetection.ARCH_AARCH64.equals(arch))
					&& !PlatformDetection.isUsingRosseta()) {
				return "osx-arm64";
			}
			return "osx-64";
		} else if (PlatformDetection.isWindows() && PlatformDetection.ARCH_X86_64.equals(arch)) {
			return "win-64";
		}
		throw new RuntimeException("Unsupported Pixi platform: " + PlatformDetection.getOs() + "-" + arch);
	}

	/**
	 * Converts a local file path to a Pixi-friendly path string.
	 *
	 * @param file the file.
	 * @return the resulting string.
	 */
	public static String toPixiPath(File file) {
		return file.getAbsolutePath().replace('\\', '/');
	}

	/**
	 * Returns the per-user cache directory for the given application subfolder.
	 *
	 * @param appSubdir the app subdir.
	 * @return the resulting file.
	 */
	public static File userCacheDir(String appSubdir) {
		String base;
		if (PlatformDetection.isWindows()) {
			String localAppData = System.getenv("LOCALAPPDATA");
			if (localAppData != null && !localAppData.trim().isEmpty()) {
				base = localAppData;
			} else {
				base = new File(System.getProperty("user.home"), "AppData" + File.separator + "Local").getAbsolutePath();
			}
		} else if (PlatformDetection.isMacOS()) {
			base = new File(System.getProperty("user.home"), "Library" + File.separator + "Caches").getAbsolutePath();
		} else {
			String xdgCache = System.getenv("XDG_CACHE_HOME");
			if (xdgCache != null && !xdgCache.trim().isEmpty()) {
				base = xdgCache;
			} else {
				base = new File(System.getProperty("user.home"), ".cache").getAbsolutePath();
			}
		}
		return new File(base, appSubdir);
	}

	private static byte[] readAllBytesJava8(InputStream is) throws IOException {
		ByteArrayOutputStream baos = new ByteArrayOutputStream();
		byte[] buffer = new byte[8192];
		int len;
		while ((len = is.read(buffer)) != -1) {
			baos.write(buffer, 0, len);
		}
		return baos.toByteArray();
	}
}

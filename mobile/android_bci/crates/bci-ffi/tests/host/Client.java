package org.bitexperiments.bci;

import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;

import static java.nio.charset.StandardCharsets.UTF_8;

// Compile against either the app's Kotlin classes or the generated
// declarations. Both use Android's System.loadLibrary("bci_jni") call.
public final class Client {
    private static native int detach(byte[] path);
    private static native boolean closed(int fd);

    private static int open(String path) {
        int fd = detach(path.getBytes(UTF_8));
        assert fd >= 0;
        return fd;
    }

    private record Source(int[] fds, String[] names) {
        static Source of(String dir) throws IOException {
            // NIO's Unicode path normalization on macOS JDK 17 triggers
            // -Xcheck:jni warnings even in a standalone Java program.
            String[] names = new File(dir).list((parent, name) -> !name.equals("corpus.json"));
            if (names == null) throw new IOException("Cannot list " + dir);
            int[] fds = Arrays.stream(names).mapToInt(name -> open(dir + "/" + name)).toArray();
            return new Source(fds, names);
        }
        void assertClosed() {
            for (int fd : fds) assert closed(fd) : "descriptor leaked " + fd;
        }
    }

    private static NativeFailure fails(String prefix, Runnable action) {
        try {
            action.run();
            throw new AssertionError("expected NativeFailure " + prefix);
        } catch (NativeFailure e) {
            assert e.getMessage().startsWith(prefix + ": ") : e;
            if (!System.getenv().getOrDefault("BCI_FFI_KOTLIN_CLASSPATH", "").isEmpty()) {
                try {
                    String expected = prefix.equals("studioSetTurnRescore") ? "RESCORE" : "NATIVE";
                    assert NativeFailure.class.getMethod("getCode").invoke(e).equals(expected) : e;
                } catch (ReflectiveOperationException missing) {
                    throw new AssertionError(missing);
                }
            }
            return e;
        }
    }

    private static String step(NativeBridge b, long id, ByteBuffer input, int start, ByteBuffer output) {
        output.clear();
        int n = b.studioStepJson(id, input, 16, 128, 8, start, true, output);
        assert n > 0 && n <= output.capacity() && output.position() == 0;
        byte[] data = new byte[n];
        output.get(data);
        String json = new String(data, UTF_8);
        assert json.startsWith("{") && json.endsWith("}") && json.contains("\"is_eof\":true");
        return json;
    }

    public static void main(String[] args) throws IOException {
        if (!Client.class.desiredAssertionStatus()) throw new AssertionError("run with -ea");
        System.load(args[0]);
        String live = args[1], lm = args[2], offline = args[3];
        String cache = live + "/test.cache";
        NativeBridge b = NativeBridge.INSTANCE;
        assert b.buildType().equals("Debug");
        assert b.studioMixedDaySupported();
        assert new String(b.probeCapabilitiesJson(), UTF_8).contains("\"cpu\"");

        fails("path", () -> b.fettuccineOpen("relative", null, null, 0, cache));
        fails("path", () -> b.fettuccineOpen(offline + "\0bad", null, null, 0, cache));
        fails("studioOpen", () -> b.studioOpen(live, null, null, null, null, null,
            0, 0, 1, 2, true, false, 0, false, cache, cache));
        fails("studioSetTurnRescore", () -> b.studioOpen(live, null, null, offline, null, null,
            0, 0, 1, 2, true, true, .35f, false, cache, cache));

        long h = b.studioOpen(live, null, null, lm, null, null,
            0, 0, 3, 2, true, true, .35f, false, cache, cache);
        assert h != 0;
        b.studioSetTurnRescore(h, null, null, null, false);
        fails("studioSetIncrementalQwen", () -> b.studioSetIncrementalQwen(h, true));
        fails("studioSetLiveQwenRescore", () -> b.studioSetLiveQwenRescore(h, true, .6, .15, true));
        b.studioSetTurnRescore(h, lm, null, null, true);
        b.studioSetIncrementalQwen(h, true);
        b.studioSetLiveQwenRescore(h, true, .6, .15, true);
        b.studioSetLiveQwenRescoreWithMargin(h, true, .6, .15, true, 1.5);
        for (double margin : new double[]{-1, Double.NaN, Double.POSITIVE_INFINITY}) {
            fails("studioSetLiveQwenRescoreWithMargin",
                () -> b.studioSetLiveQwenRescoreWithMargin(h, true, .6, .15, true, margin));
        }
        fails("studioSetLiveQwenRescore", () -> b.studioSetLiveQwenRescore(h, true, Double.NaN, .15, false));
        String cached = new String(b.studioRunBenchmarkJson(h, live + "/corpus.json", false, "turn_rescore"), UTF_8);
        assert cached.contains("\"incremental_qwen\":true") && cached.contains("\"cache_hit_tokens\"");
        String options = """
            bci+qwen:v1:{"turn":{"pass2_union_beam":8,"pass2_weight":0.5,
            "truecase_and_question":true,"cross_turn_context_turns":1,"user_lexicon":["Dr. Patel","José"]},
            "preserve_digits":true,"incremental":true,"live":true,"lambda":0.3,
            "hysteresis_delta":2.0,"word_boundary_only":false,"margin_threshold":1.5,
            "delay_terminal_collection":true,"escalation_beam":8,"escalation_margin":1.5}
            """;
        b.studioSetTurnRescore(h, options, null, null, true);
        for (String bad : new String[]{options.replace("0.5", "1.5"), options.replace("beam\":8", "beam\":7"),
                "bci+qwen:v1:{}"}) {
            fails("studioSetTurnRescore", () -> b.studioSetTurnRescore(h, bad, null, null, true));
        }
        // Failed settings updates must not unload the previous LM, lose
        // the accepted tuning, or include the proper-name list in reports.
        String configured = new String(b.studioRunBenchmarkJson(h, live + "/corpus.json", false, "turn_rescore"), UTF_8);
        assert configured.contains("\"pass2_union_candidates\":") && configured.contains("\"question_scoring\":true");
        assert configured.contains("\"cross_turn_context_turns\":0") && !configured.contains("Patel");
        String greedy = new String(b.studioRunBenchmarkJson(h, live + "/corpus.json", false, "greedy"), UTF_8);
        assert !greedy.contains("pass2_union_candidates") && !greedy.contains("Patel");
        b.studioSetLiveQwenRescore(h, false, 0, 0, false);
        b.studioSetIncrementalQwen(h, false);
        fails("studioSetTurnRescore", () -> b.studioSetTurnRescore(h, offline, null, null, true));
        fails("studioReset", () -> b.studioReset(h, 41));

        int size = 16 * 128 * Float.BYTES;
        var x = ByteBuffer.allocateDirect(size).order(ByteOrder.nativeOrder());
        var out = ByteBuffer.allocateDirect(256 * 1024);
        b.studioReset(h, 3);
        fails("studioStepJson", () -> step(b, h, x, 16, out));
        fails("studioStepJson", () -> step(b, h, ByteBuffer.allocate(size), 0, out));
        fails("studioStepJson", () -> step(b, h, x, 0, out.asReadOnlyBuffer()));
        fails("studioStepJson", () -> step(b, h, x, 0, ByteBuffer.allocate(1024)));
        var misaligned = ByteBuffer.allocateDirect(size + 1).position(1).slice();
        fails("studioStepJson", () -> step(b, h, misaligned, 0, out));
        for (float v : new float[]{65504f, -65504f, Float.NaN, Float.POSITIVE_INFINITY}) {
            x.putFloat(0, v);
            fails("studioStepJson", () -> step(b, h, x, 0, out));
        }
        for (int i = 0; i < 15 * 128; ++i) x.putFloat(i * Float.BYTES, -100);
        // A zero offset is explicit, even when the day changes. Inferring
        // an outgoing mask would leave just one observation and no wake.
        assert step(b, h, x, 0, out).contains("\"woke\":true");
        // The controller consumed the quantum before discovering the short
        // destination. Do not accept a retry until the caller resets it.
        NativeFailure overflow = fails("studioStepJson", () -> step(b, h, x, 0, ByteBuffer.allocateDirect(1)));
        assert overflow.getMessage().contains("Prediction exceeds session buffer") : overflow;
        NativeFailure retry = fails("studioStepJson", () -> step(b, h, x, 0, out));
        assert retry.getMessage().contains("Reset before retrying") : retry;
        b.studioReset(h, 3);
        assert step(b, h, x, 15, out).contains("\"awake\":false");
        String report = new String(b.studioRunBenchmarkJson(h, live + "/corpus.json", false, "greedy"), UTF_8);
        assert report.contains("\"split\":\"val\"");
        b.studioClose(h);
        fails("handle", () -> b.studioReset(h, 8));
        fails("handle", () -> b.studioSetIncrementalQwen(h, false));
        fails("handle", () -> b.studioSetLiveQwenRescore(h, false, 0, 0, false));

        Source speech = Source.of(live), q = Source.of(lm);
        long byFd = b.studioOpen(null, speech.fds, speech.names, null, q.fds, q.names,
            0, 0, 1, 2, true, true, .35f, false, cache, cache);
        speech.assertClosed();
        q.assertClosed();
        assert step(b, byFd, x, 0, out).contains("\"awake\":true");
        b.studioClose(byFd);

        Source bad = Source.of(live), unused = Source.of(lm);
        bad.names[0] = null;
        fails("pack", () -> b.studioOpen(null, bad.fds, bad.names, null, unused.fds, unused.names,
            0, 0, 1, 2, true, true, .35f, false, cache, cache));
        bad.assertClosed();
        unused.assertClosed();
        int duplicated = open("/dev/null");
        fails("pack", () -> b.studioOpen(null, new int[]{duplicated}, new String[]{"a"},
            null, new int[]{duplicated}, new String[]{"b"}, 0, 0, 1, 2, true, true, .35f, false, cache, cache));
        assert closed(duplicated);
        Source skipped = Source.of(lm);
        fails("handle", () -> b.studioSetTurnRescore(h, null, skipped.fds, skipped.names, true));
        skipped.assertClosed();
        int[] oversized = new int[33];
        Arrays.setAll(oversized, i -> open("/dev/null"));
        fails("pack", () -> b.fettuccineOpen(null, oversized, new String[33], 0, cache));
        for (int fd : oversized) assert closed(fd);
        // Malformed batches can repeat a descriptor across chunks and
        // across packs. The last element of the second batch transfers too.
        int repeated = open("/dev/null"), last = open("/dev/null");
        int[] many = new int[65537];
        Arrays.fill(many, repeated);
        many[many.length - 1] = last;
        fails("pack", () -> b.studioOpen(null, new int[]{repeated}, new String[]{"a"},
            null, many, null, 0, 0, 1, 2, true, false, .35f, false, cache, cache));
        assert closed(repeated) && closed(last);
        Source invalidCache = Source.of(offline);
        fails("path", () -> b.fettuccineOpen(null, invalidCache.fds, invalidCache.names, 0, "bad"));
        invalidCache.assertClosed();

        Source off = Source.of(offline);
        long o = b.fettuccineOpen(null, off.fds, off.names, 0, cache);
        off.assertClosed();
        assert o != 0;
        fails("handle", () -> b.studioClose(o));
        float[] w = new float[128 * 128], bias = new float[128], gain = new float[128];
        Arrays.fill(gain, 1);
        for (int i = 0; i < 128; ++i) w[129 * i] = 1;
        b.fettuccineSetPreAdapter(o, 1, w, bias, gain);
        w[0] = Float.NaN;
        fails("fettuccineSetPreAdapter", () -> b.fettuccineSetPreAdapter(o, 2, w, bias, gain));
        b.fettuccineSetPreAdapter(o, 0, null, null, null);
        float[] data = new float[17 * 128];
        fails("fettuccineDecodeJson", () -> b.fettuccineDecodeJson(o, data, 17, 128, 3, 4, 1));
        assert new String(b.fettuccineDecodeJson(o, data, 17, 128, 8, 4, 1), UTF_8).contains("\"token_ids\"");
        b.fettuccineClose(o);
        fails("handle", () -> b.fettuccineClose(o));
        b.fettuccineClose(0);
        b.studioClose(0);
        System.out.println("JNI client passed 15 original methods, the live margin extension, mixed-day and detached FD checks");
    }
}

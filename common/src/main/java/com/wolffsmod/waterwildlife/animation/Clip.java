package com.wolffsmod.waterwildlife.animation;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.ToIntFunction;

/**
 * One looping movement, linear between its keyframes.
 *
 * <p>
 * A pose is an array with {@link #VALUES} numbers for each bone: rotation in radians and position, both to
 * be added to the bone at rest, and scale.
 */
public final class Clip
{
    public static final int VALUES = 9;
    static final Clip NONE = new Clip(1.0F, List.of());
    private static final List<String> CHANNELS = List.of("rotation", "position", "scale");

    private final float length;
    private final Track[] tracks;

    private Clip(float length, List<Track> tracks)
    {
        this.length = length;
        this.tracks = tracks.toArray(Track[]::new);
    }

    /** One moving property of a bone. `target` is where it starts in a pose, `values` holds three numbers for each time. */
    private record Track(int target, float[] times, float[] values)
    {}

    float length()
    {
        return this.length;
    }

    static void rest(float[] pose)
    {
        Arrays.fill(pose, 0.0F);
        for (int bone = 0; bone < pose.length; bone += VALUES)
            Arrays.fill(pose, bone + 6, bone + VALUES, 1.0F);
    }

    /** Moves what this clip animates from where it is in the pose towards the clip, all the way at a share of 1. */
    void apply(double seconds, float share, float[] pose)
    {
        float time = (float) (seconds % this.length);
        for (Track track : this.tracks)
        {
            float[] times = track.times;
            int before = 0;
            int after = times.length - 1;
            while (after - before > 1)
            {
                int middle = (before + after) >>> 1;
                if (times[middle] <= time)
                    before = middle;
                else
                    after = middle;
            }
            float way = after == before ? 0.0F : Math.min(Math.max((time - times[before]) / (times[after] - times[before]), 0.0F), 1.0F);
            for (int axis = 0; axis < 3; axis++)
            {
                float start = track.values[before * 3 + axis];
                float value = start + way * (track.values[after * 3 + axis] - start);
                float old = pose[track.target + axis];
                pose[track.target + axis] = old + share * (value - old);
            }
        }
    }

    // ---- reading

    /** Reads a clip of a Bedrock animation file. `bones` says which place a bone has in a pose. */
    static Clip read(JsonObject json, ToIntFunction<String> bones)
    {
        List<Track> tracks = new ArrayList<>();
        float last = 0.0F;
        for (Map.Entry<String, JsonElement> bone : json.getAsJsonObject("bones").entrySet())
        {
            for (Map.Entry<String, JsonElement> channel : bone.getValue().getAsJsonObject().entrySet())
            {
                int kind = CHANNELS.indexOf(channel.getKey());
                if (kind < 0)
                    continue;
                Track track = track(bones.applyAsInt(bone.getKey()) * VALUES + kind * 3, kind == 0, channel.getValue());
                tracks.add(track);
                last = Math.max(last, track.times[track.times.length - 1]);
            }
        }
        float length = json.has("animation_length") ? json.get("animation_length").getAsFloat() : last;
        return new Clip(length > 0.0F ? length : 1.0F, tracks);
    }

    private static Track track(int target, boolean rotation, JsonElement keyframes)
    {
        // Something that never changes may stand there without keyframes.
        boolean constant = !keyframes.isJsonObject() || keyframes.getAsJsonObject().has("vector");
        List<Map.Entry<Float, JsonElement>> keys = constant
            ? List.of(Map.entry(0.0F, keyframes))
            : keyframes.getAsJsonObject().entrySet().stream().map(key -> Map.entry(Float.parseFloat(key.getKey()), key.getValue())).sorted(Map.Entry.comparingByKey()).toList();
        float[] times = new float[keys.size()];
        float[] values = new float[keys.size() * 3];
        for (int i = 0; i < times.length; i++)
        {
            times[i] = keys.get(i).getKey();
            for (int axis = 0; axis < 3; axis++)
            {
                float value = number(keys.get(i).getValue(), axis);
                // In a file, turns are in degrees, and those about X and Y run the other way than in the game.
                values[i * 3 + axis] = rotation ? (float) Math.toRadians(axis < 2 ? -value : value) : value;
            }
        }
        return new Track(target, times, values);
    }

    /** Numbers only: Molang formulas are refused, and easings are ignored. */
    private static float number(JsonElement value, int axis)
    {
        if (value.isJsonObject())
        {
            JsonObject detailed = value.getAsJsonObject();
            return number(detailed.has("vector") ? detailed.get("vector") : detailed.get("post"), axis);
        }
        if (value.isJsonArray())
        {
            JsonArray vector = value.getAsJsonArray();
            return vector.get(axis).getAsFloat();
        }
        return value.getAsFloat();
    }
}

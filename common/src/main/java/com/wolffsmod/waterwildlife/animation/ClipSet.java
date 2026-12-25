package com.wolffsmod.waterwildlife.animation;

import com.google.gson.JsonElement;
import com.google.gson.JsonParser;

import java.io.Reader;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

/** All movements of a species, from one animation file. */
public final class ClipSet
{
    public static final ClipSet EMPTY = new ClipSet();

    private final List<String> bones = new ArrayList<>();
    private final Map<String, Clip> clips = new HashMap<>();

    private ClipSet()
    {}

    public static ClipSet read(Reader file)
    {
        ClipSet set = new ClipSet();
        for (Map.Entry<String, JsonElement> clip : JsonParser.parseReader(file).getAsJsonObject().getAsJsonObject("animations").entrySet())
            set.clips.put(clip.getKey(), Clip.read(clip.getValue().getAsJsonObject(), set::indexOf));
        return set;
    }

    private int indexOf(String bone)
    {
        if (!this.bones.contains(bone))
            this.bones.add(bone);
        return this.bones.indexOf(bone);
    }

    /** Every bone that a clip moves, in the order of a pose. */
    public List<String> bones()
    {
        return this.bones;
    }

    /** What the clips are called, without the species in front. */
    public Set<String> movements()
    {
        return this.clips.keySet().stream().map(name -> name.substring(name.lastIndexOf('.') + 1)).collect(Collectors.toSet());
    }

    public float[] newPose()
    {
        return new float[this.bones.size() * Clip.VALUES];
    }

    /** A clip that is missing, for example from a resource pack, leaves the animal at rest. */
    Clip get(String name)
    {
        return this.clips.getOrDefault(name, Clip.NONE);
    }
}

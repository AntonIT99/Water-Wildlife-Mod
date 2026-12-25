package com.wolffsmod.waterwildlife.guide;

import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import org.jetbrains.annotations.Nullable;

import net.minecraft.nbt.CompoundTag;

import java.util.HashMap;
import java.util.Map;

/** What one player knows of the wildlife: the species watched so far, and the longest catch of each. */
public final class Journal
{
    private static final String LENGTH = "Length";
    private static final String DAY = "Day";

    private final Map<String, Entry> entries = new HashMap<>();

    /**
     * @param longest
     *            the longest one caught, in cm, or 0 if none was
     * @param day
     *            the day of the world on which it was caught
     */
    public record Entry(int longest, long day)
    {
        private static final Entry WATCHED = new Entry(0, 0L);

        public boolean isCaught()
        {
            return this.longest > 0;
        }
    }

    public static Journal load(CompoundTag tag)
    {
        Journal journal = new Journal();
        for (String species : tag.getAllKeys())
        {
            CompoundTag entry = tag.getCompound(species);
            journal.entries.put(species, new Entry(entry.getInt(LENGTH), entry.getLong(DAY)));
        }
        return journal;
    }

    public CompoundTag save()
    {
        CompoundTag tag = new CompoundTag();
        this.entries.forEach((species, entry) ->
        {
            CompoundTag saved = new CompoundTag();
            if (entry.isCaught())
            {
                saved.putInt(LENGTH, entry.longest);
                saved.putLong(DAY, entry.day);
            }
            tag.put(species, saved);
        });
        return tag;
    }

    /** Null for a species the player has not seen yet. */
    @Nullable
    public Entry entry(String species)
    {
        return this.entries.get(species);
    }

    /** Under what an event is noted: beside the species, whose names have no such beginning. */
    public static String keyOf(WaterEvent event)
    {
        return "event/" + event.id();
    }

    /** Whether the species was new. */
    public boolean watch(String species)
    {
        return this.entries.putIfAbsent(species, Entry.WATCHED) == null;
    }

    /** Whether it was the longest so far. In whole centimetres, as the player reads it: 34.2 does not beat 34.1. */
    public boolean land(String species, double length, long day)
    {
        int centimetres = (int) Math.round(length);
        Entry last = this.entries.get(species);
        if (last != null && last.longest >= centimetres)
            return false;
        this.entries.put(species, new Entry(centimetres, day));
        return true;
    }
}

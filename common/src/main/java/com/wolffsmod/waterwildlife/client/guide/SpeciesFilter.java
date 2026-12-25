package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.guide.Journal;
import org.jetbrains.annotations.Nullable;

import java.util.Locale;

/** Which species the lists of the field guide show. */
enum SpeciesFilter
{
    ALL, SEEN, UNSEEN,
    /** Seen, but not caught. Leaves out what nobody can catch, or the list could never be finished. */
    UNCAUGHT;

    /**
     * @param entry
     *            what the player knows of the species, or null if it was not seen yet
     * @param catchable
     *            whether a rod or a bucket can catch it
     */
    boolean shows(@Nullable Journal.Entry entry, boolean catchable)
    {
        return switch (this)
        {
            case ALL -> true;
            case SEEN -> entry != null;
            case UNSEEN -> entry == null;
            case UNCAUGHT -> entry != null && !entry.isCaught() && catchable;
        };
    }

    SpeciesFilter next()
    {
        return values()[(ordinal() + 1) % values().length];
    }

    String id()
    {
        return name().toLowerCase(Locale.ROOT);
    }
}

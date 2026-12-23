package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.ecology.Inhabitant;
import com.wolffsmod.waterwildlife.ecology.Realm;

import java.util.ArrayList;
import java.util.Collection;
import java.util.EnumMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;

/**
 * The lists of the field guide, a chapter for each realm that has species. One that is native to several is in
 * all of their chapters, but its own pages come only once, with the first of them.
 */
final class Chapters<S extends Inhabitant>
{
    private final Map<Realm, List<S>> chapters = new EnumMap<>(Realm.class);
    private final List<Page<S>> pages = new ArrayList<>();

    /**
     * @param first
     *            whether the chapter begins here, with its map
     */
    record Page<S>(Realm realm, boolean first, List<S> rows)
    {}

    /**
     * @param firstRows
     *            how many species the first page of a chapter has room for
     * @param moreRows
     *            the same for the pages after it
     */
    Chapters(Collection<S> species, int firstRows, int moreRows)
    {
        for (Realm realm : Realm.values())
        {
            // One without realms is at home everywhere.
            List<S> natives = species.stream().filter(one -> one.habitat().realms().isEmpty() || one.habitat().realms().contains(realm)).toList();
            if (natives.isEmpty())
                continue;
            this.chapters.put(realm, natives);
            int from = 0;
            while (from < natives.size())
            {
                int to = Math.min(natives.size(), from + (from == 0 ? firstRows : moreRows));
                this.pages.add(new Page<>(realm, from == 0, natives.subList(from, to)));
                from = to;
            }
        }
    }

    /** In the order of the chapters. */
    List<Realm> realms()
    {
        return List.copyOf(this.chapters.keySet());
    }

    List<S> of(Realm realm)
    {
        return this.chapters.get(realm);
    }

    /** All chapters one after the other. Each begins on a page of its own. */
    List<Page<S>> pages()
    {
        return this.pages;
    }

    int firstPage(Realm realm)
    {
        for (int i = 0; i < this.pages.size(); i++)
            if (this.pages.get(i).realm == realm)
                return i;
        throw new IllegalArgumentException("No chapter about " + realm);
    }

    /** Every species once, in the order in which the chapters name them. */
    List<S> species()
    {
        LinkedHashSet<S> all = new LinkedHashSet<>();
        this.chapters.values().forEach(all::addAll);
        return List.copyOf(all);
    }
}

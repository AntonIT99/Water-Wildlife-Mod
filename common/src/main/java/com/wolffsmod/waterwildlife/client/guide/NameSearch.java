package com.wolffsmod.waterwildlife.client.guide;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.Locale;
import java.util.function.Function;

/** Finds species by their names, however these are accented, hyphenated or capitalised. */
final class NameSearch
{
    private NameSearch()
    {}

    /**
     * All whose names contain every word of the query. First come those in which each of them begins a word, so that
     * "ray" finds the rays before the grayling. Within both groups the order stays.
     */
    static <S> List<S> find(Collection<S> all, String query, Function<S, String> names)
    {
        List<S> found = new ArrayList<>();
        List<S> within = new ArrayList<>();
        String wanted = plain(query).strip();
        if (wanted.isEmpty())
            return found;
        String[] words = wanted.split(" +");
        for (S one : all)
        {
            String text = " " + plain(names.apply(one));
            if (containsAll(text, words, " "))
                found.add(one);
            else if (containsAll(text, words, ""))
                within.add(one);
        }
        found.addAll(within);
        return found;
    }

    private static boolean containsAll(String text, String[] words, String before)
    {
        for (String word : words)
            if (!text.contains(before + word))
                return false;
        return true;
    }

    /** Without what is easily left out or hard to type on another keyboard. */
    static String plain(String text)
    {
        return Normalizer.normalize(text, Normalizer.Form.NFD).replaceAll("\\p{M}", "").toLowerCase(Locale.ROOT).replace("ß", "ss").replace("œ", "oe").replace("æ", "ae").replace("ø", "o")
            .replace('’', '\'').replace('-', ' ');
    }
}

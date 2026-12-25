package com.wolffsmod.waterwildlife.client.guide;

import com.wolffsmod.waterwildlife.guide.Journal;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class SpeciesFilterTest
{
    private static List<SpeciesFilter> showing(Journal.Entry entry, boolean catchable)
    {
        return Arrays.stream(SpeciesFilter.values()).filter(filter -> filter.shows(entry, catchable)).toList();
    }

    @Test
    void eachStageHasItsFilter()
    {
        assertEquals(List.of(SpeciesFilter.ALL, SpeciesFilter.UNSEEN), showing(null, true));
        assertEquals(List.of(SpeciesFilter.ALL, SpeciesFilter.SEEN, SpeciesFilter.UNCAUGHT), showing(new Journal.Entry(0, 0L), true));
        assertEquals(List.of(SpeciesFilter.ALL, SpeciesFilter.SEEN), showing(new Journal.Entry(30, 4L), true));
    }

    /** A whale would stay on the list of what is still to be caught for ever. */
    @Test
    void whatNobodyCanCatchIsNotMissing()
    {
        assertEquals(List.of(SpeciesFilter.ALL, SpeciesFilter.SEEN), showing(new Journal.Entry(0, 0L), false));
    }
}

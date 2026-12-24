package com.wolffsmod.waterwildlife.ecology;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SettledAreaTest
{
    @Test
    void theUsualAreaKeepsTheLimitsAsConfigured()
    {
        SettledArea usual = SettledArea.of(SettledArea.USUAL_SIZE, 10);
        assertEquals(new SettledArea(96.0, 80.0, 128.0, 96.0), usual);
        assertEquals(1, usual.regionsAround());
        for (Guild guild : Guild.values())
            assertEquals(guild.usualLimit(), usual.limit(guild.usualLimit()));
        // A higher simulation distance changes nothing, and a server that has none is no reason to leave its waters empty.
        assertEquals(usual, SettledArea.of(SettledArea.USUAL_SIZE, 32));
        assertEquals(usual, SettledArea.of(SettledArea.USUAL_SIZE, 0));
    }

    @Test
    void aLowSimulationDistanceShrinksAreaAndLimits()
    {
        SettledArea small = SettledArea.of(SettledArea.USUAL_SIZE, 5);
        assertEquals(80.0, small.reach());
        assertEquals(80.0, small.reachOfGiants());
        assertEquals(45, small.limit(65));
        assertEquals(1, small.limit(1));
        assertEquals(0, small.limit(0));
    }

    @Test
    void aLargerAreaHoldsMore()
    {
        SettledArea large = SettledArea.of(SettledArea.LARGEST_SIZE, 10);
        assertEquals(160.0, large.reach());
        assertEquals(2, large.regionsAround());
        assertEquals(181, large.limit(65));
        assertEquals(SettledArea.of(SettledArea.USUAL_SIZE, 6).reach(), SettledArea.of(SettledArea.LARGEST_SIZE, 6).reach());
    }

    /** Else animals would be taken away as soon as they appear, or stand still. */
    @Test
    void whatAppearsIsAlwaysInsideTheArea()
    {
        for (int size = SettledArea.SMALLEST_SIZE; size <= SettledArea.LARGEST_SIZE; size++)
            for (int chunks = 3; chunks <= 32; chunks++)
            {
                SettledArea area = SettledArea.of(size, chunks);
                assertTrue(area.farthest() < area.reach() && area.farthest() > 44.0, area.toString());
                assertTrue(area.farthestOfGiants() < area.reachOfGiants() && area.reachOfGiants() <= chunks * 16.0, area.toString());
            }
    }
}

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
        assertEquals(new SettledArea(96.0, 80.0, 64.0, 56.0, 128.0, 96.0), usual);
        assertEquals(1, usual.regionsAround());
        for (Guild guild : Guild.values())
            assertEquals(guild.usualLimit(), usual.limit(guild, guild.usualLimit()));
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
        assertEquals(14, small.limit(Guild.LARGE_FISH, 20));
        assertEquals(1, small.limit(Guild.LARGE_FISH, 1));
        assertEquals(0, small.limit(Guild.LARGE_FISH, 0));
        // Small fish settle nearer anyway, until even that is too far.
        assertEquals(150, small.limit(Guild.SMALL_FISH, 150));
        assertEquals(84, SettledArea.of(SettledArea.USUAL_SIZE, 3).limit(Guild.SMALL_FISH, 150));
    }

    @Test
    void aLargerAreaHoldsMore()
    {
        SettledArea large = SettledArea.of(SettledArea.LARGEST_SIZE, 10);
        assertEquals(160.0, large.reach());
        assertEquals(2, large.regionsAround());
        assertEquals(56, large.limit(Guild.LARGE_FISH, 20));
        // Nobody sees small fish out there.
        assertEquals(150, large.limit(Guild.SMALL_FISH, 150));
        assertEquals(SettledArea.of(SettledArea.USUAL_SIZE, 6).reach(), SettledArea.of(SettledArea.LARGEST_SIZE, 6).reach());
    }

    /** The limits say little by themselves: spread over too wide an area, many fish are few to see. */
    @Test
    void aDiverHasFishInSight()
    {
        SettledArea usual = SettledArea.of(SettledArea.USUAL_SIZE, 10);
        assertTrue(within(32.0, usual, Guild.SMALL_FISH) > 35.0);
        assertTrue(within(32.0, usual, Guild.BOTTOM_DWELLER) > 10.0);
        assertTrue(within(32.0, usual, Guild.PREDATOR) < 3.0, "more hunters than fish to hunt");
    }

    /** If they are spread evenly, at a limit that is reached. */
    private static double within(double blocks, SettledArea area, Guild guild)
    {
        double part = blocks / area.reach(guild, false);
        return area.limit(guild, guild.usualLimit()) * part * part;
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
                assertTrue(area.farthestNearby() < area.reachNearby() && area.farthestNearby() > 44.0 && area.reachNearby() <= area.reach(), area.toString());
                assertTrue(area.farthestOfGiants() < area.reachOfGiants() && area.reachOfGiants() <= chunks * 16.0, area.toString());
            }
    }
}

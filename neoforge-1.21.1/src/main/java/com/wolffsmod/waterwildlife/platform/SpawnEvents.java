package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.world.VanillaFish;
import net.neoforged.neoforge.event.level.LevelEvent;

import java.util.List;

final class SpawnEvents
{
    private SpawnEvents()
    {}

    /** Takes disabled fish out of the draw, so their share of attempts goes to the other species. */
    static void onPotentialSpawns(LevelEvent.PotentialSpawns event)
    {
        // Copied, because the list is a live view of what is being removed from.
        List.copyOf(event.getSpawnerDataList()).stream().filter(data -> VanillaFish.isSpawnDisabled(data.type)).forEach(event::removeSpawnerData);
    }
}

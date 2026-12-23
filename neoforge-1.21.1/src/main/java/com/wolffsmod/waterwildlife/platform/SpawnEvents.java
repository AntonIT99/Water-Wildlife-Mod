package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.fishing.Angling;
import com.wolffsmod.waterwildlife.guide.Watching;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.world.VanillaFish;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import net.neoforged.neoforge.event.entity.RegisterSpawnPlacementsEvent;
import net.neoforged.neoforge.event.level.LevelEvent;
import net.neoforged.neoforge.event.tick.LevelTickEvent;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.SpawnPlacementTypes;
import net.minecraft.world.entity.SpawnPlacements;
import net.minecraft.world.level.levelgen.Heightmap;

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

    static void onLevelTick(LevelTickEvent.Post event)
    {
        if (event.getLevel() instanceof ServerLevel level)
            tick(level);
    }

    private static void tick(ServerLevel level)
    {
        WildlifeSpawner.tick(level);
        Angling.tick(level);
        Watching.tick(level);
    }

    static void onRegisterPlacements(RegisterSpawnPlacementsEvent event)
    {
        WildlifeEntities.registerSpawnPlacements(new WildlifeEntities.WaterPlacementSink()
        {
            @Override
            public <T extends Mob> void register(EntityType<T> type, SpawnPlacements.SpawnPredicate<T> rule)
            {
                event.register(type, SpawnPlacementTypes.IN_WATER, Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, rule, RegisterSpawnPlacementsEvent.Operation.REPLACE);
            }
        });
    }
}

package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.fishing.Angling;
import com.wolffsmod.waterwildlife.guide.Watching;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.world.VanillaFish;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.event.entity.SpawnPlacementRegisterEvent;
import net.minecraftforge.event.level.LevelEvent;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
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

    static void onLevelTick(TickEvent.LevelTickEvent event)
    {
        if (event.phase == TickEvent.Phase.END && event.level instanceof ServerLevel level)
            tick(level);
    }

    private static void tick(ServerLevel level)
    {
        WildlifeSpawner.tick(level);
        Angling.tick(level);
        Watching.tick(level);
    }

    static void onRegisterPlacements(SpawnPlacementRegisterEvent event)
    {
        WildlifeEntities.registerSpawnPlacements(new WildlifeEntities.WaterPlacementSink()
        {
            @Override
            public <T extends Mob> void register(EntityType<T> type, SpawnPlacements.SpawnPredicate<T> rule)
            {
                event.register(type, SpawnPlacements.Type.IN_WATER, Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, rule, SpawnPlacementRegisterEvent.Operation.REPLACE);
            }
        });
    }
}

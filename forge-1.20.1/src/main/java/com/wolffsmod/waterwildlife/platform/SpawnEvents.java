package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.dev.SpawnBenchmark;
import com.wolffsmod.waterwildlife.diving.Divers;
import com.wolffsmod.waterwildlife.fishing.Angling;
import com.wolffsmod.waterwildlife.guide.LocalWaters;
import com.wolffsmod.waterwildlife.guide.Watching;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;
import com.wolffsmod.waterwildlife.world.OtherAquatics;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import net.minecraftforge.event.TickEvent;
import net.minecraftforge.event.entity.SpawnPlacementRegisterEvent;
import net.minecraftforge.event.entity.living.MobSpawnEvent;
import net.minecraftforge.event.level.LevelEvent;
import net.minecraftforge.eventbus.api.Event;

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

    /** Takes disabled mobs out of the draw, so their share of attempts goes to the other species. */
    static void onPotentialSpawns(LevelEvent.PotentialSpawns event)
    {
        if (!(event.getLevel() instanceof ServerLevel level))
            return;
        // Copied, because the list is a live view of what is being removed from.
        List.copyOf(event.getSpawnerDataList()).stream().filter(data -> OtherAquatics.isSpawnDisabled(data.type, level)).forEach(event::removeSpawnerData);
    }

    /** New land gets its first animals without the draw above, turtles among them. */
    static void onPositionCheck(MobSpawnEvent.PositionCheck event)
    {
        if (OtherAquatics.isSpawnDisabled(event.getEntity().getType(), event.getLevel().getLevel(), event.getSpawnType()))
            event.setResult(Event.Result.DENY);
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
        Divers.tick(level);
        Watching.tick(level);
        LocalWaters.tick(level);
        SpawnBenchmark.tick(level);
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

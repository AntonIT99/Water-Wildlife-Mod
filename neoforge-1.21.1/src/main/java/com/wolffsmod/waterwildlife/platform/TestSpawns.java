package com.wolffsmod.waterwildlife.platform;

import com.wolffsmod.waterwildlife.world.VanillaAquatic;
import net.neoforged.neoforge.common.NeoForge;
import net.neoforged.neoforge.event.EventHooks;
import net.neoforged.neoforge.event.entity.living.MobSpawnEvent;

import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.random.WeightedRandomList;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.MobSpawnType;
import net.minecraft.world.level.biome.MobSpawnSettings;

/** Asks the loader's events whether a mob may spawn, for the game tests. */
public final class TestSpawns
{
    private TestSpawns()
    {}

    /** Runs a test that changes the config. It has to change it back, for others run beside it. NeoForge writes no file until told to. */
    public static void withConfig(Runnable test)
    {
        test.run();
    }

    public static void disableAllOthers(boolean disabled)
    {
        WildlifeConfig.DISABLE_ALL_OTHER_AQUATIC_SPAWNS.set(disabled);
    }

    public static void disable(VanillaAquatic mob, boolean disabled)
    {
        WildlifeConfig.DISABLE_VANILLA.get(mob).set(disabled);
    }

    /** Whether the type is still drawn when a biome lists it. */
    public static boolean isDrawn(EntityType<?> type, ServerLevel level, BlockPos pos)
    {
        return !EventHooks.getPotentialSpawns(level, type.getCategory(), pos, WeightedRandomList.create(new MobSpawnSettings.SpawnerData(type, 1, 1, 1))).isEmpty();
    }

    /** Whether the mod forbids the mob its place, whatever vanilla's own rules say about it. */
    public static boolean isRefused(Mob mob, ServerLevel level, MobSpawnType reason)
    {
        MobSpawnEvent.PositionCheck event = new MobSpawnEvent.PositionCheck(mob, level, reason, null);
        NeoForge.EVENT_BUS.post(event);
        return event.getResult() == MobSpawnEvent.PositionCheck.Result.FAIL;
    }
}

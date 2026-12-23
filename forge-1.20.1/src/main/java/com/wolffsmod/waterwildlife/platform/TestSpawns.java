package com.wolffsmod.waterwildlife.platform;

import com.electronwill.nightconfig.core.CommentedConfig;
import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.world.VanillaAquatic;
import net.minecraftforge.common.MinecraftForge;
import net.minecraftforge.event.ForgeEventFactory;
import net.minecraftforge.event.entity.living.MobSpawnEvent;
import net.minecraftforge.eventbus.api.Event;
import net.minecraftforge.fml.config.ConfigTracker;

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

    /** Runs a test that changes the config. Forge would save every change and read the file again while the test runs, so it gets a config without a file. */
    public static void withConfig(Runnable test)
    {
        CommentedConfig saved = ConfigTracker.INSTANCE.fileMap().get(WaterWildlife.MOD_ID + "-common.toml").getConfigData();
        WildlifeConfig.SPEC.setConfig(CommentedConfig.inMemory());
        try
        {
            test.run();
        }
        finally
        {
            WildlifeConfig.SPEC.setConfig(saved);
        }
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
        return !ForgeEventFactory.getPotentialSpawns(level, type.getCategory(), pos, WeightedRandomList.create(new MobSpawnSettings.SpawnerData(type, 1, 1, 1))).isEmpty();
    }

    /** Whether the mod forbids the mob its place, whatever vanilla's own rules say about it. */
    public static boolean isRefused(Mob mob, ServerLevel level, MobSpawnType reason)
    {
        MobSpawnEvent.PositionCheck event = new MobSpawnEvent.PositionCheck(mob, level, reason, null);
        MinecraftForge.EVENT_BUS.post(event);
        return event.getResult() == Event.Result.DENY;
    }
}

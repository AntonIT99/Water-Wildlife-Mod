package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.PopulationRules;
import com.wolffsmod.waterwildlife.platform.LevelMemory;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.registry.WildlifeEntities;

import net.minecraft.nbt.CompoundTag;
import net.minecraft.nbt.ListTag;
import net.minecraft.nbt.Tag;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.Level;

import java.util.HashMap;
import java.util.Map;

/**
 * How full the regions of a dimension are, saved with the world. Only those are in it that have lost
 * animals and not yet recovered. What time does is worked out when someone looks, so waters that nobody
 * visits cost nothing.
 */
public final class Populations extends LevelMemory
{
    private static final String NAME = WaterWildlife.MOD_ID + "_populations";
    private static final String REGIONS_TAG = "Regions";
    private static final String X_TAG = "X";
    private static final String Z_TAG = "Z";
    private static final String GAME_TIME_TAG = "GameTime";
    private static final String DAY_TIME_TAG = "DayTime";
    private static final String LEVELS_TAG = "Levels";
    /** Nothing changes visibly in less time. */
    private static final int UPDATE_TICKS = 600;

    private final ServerLevel level;
    private final Map<Long, Region> regions = new HashMap<>();

    /**
     * @param levels
     *            by the id of the species; those at their usual number are missing
     */
    private record Region(Map<String, Double> levels, long gameTime, long dayTime)
    {}

    private Populations(ServerLevel level)
    {
        this.level = level;
    }

    public static Populations of(ServerLevel level)
    {
        return LevelMemory.of(level, NAME, () -> new Populations(level), tag -> load(level, tag));
    }

    private static PopulationRules rules()
    {
        return new PopulationRules(WildlifeConfig.fishPerVisibleFish(), WildlifeConfig.lowestLevel(), WildlifeConfig.recoverySpeed(), WildlifeConfig.predatorInfluence(),
            WildlifeConfig.speciesCanDieOut());
    }

    /**
     * How full a region is of each species.
     *
     * @param stock
     *            what the region holds usually. An empty one means that nothing is known about it yet
     */
    Map<String, Double> levels(int x, int z, Map<WildSpecies, Integer> stock)
    {
        if (this.regions.isEmpty() || !WildlifeConfig.populationsEnabled())
            return Map.of();
        Region region = this.regions.get(ChunkPos.asLong(x, z));
        if (region == null)
            return Map.of();
        if (!stock.isEmpty() && ticksSince(region) >= UPDATE_TICKS)
            return update(x, z, region, stock);
        return region.levels;
    }

    /** Takes one animal away for good. */
    void lose(int x, int z, WildSpecies species, Map<WildSpecies, Integer> stock)
    {
        if (!WildlifeConfig.populationsEnabled())
            return;
        Region region = this.regions.get(ChunkPos.asLong(x, z));
        Map<String, Double> levels = new HashMap<>(region == null ? Map.of() : update(x, z, region, stock));
        // One that was only passing through counts as if a group of its kind lived here.
        int usual = stock.getOrDefault(species, species.habitat().minGroup());
        levels.put(species.id(), rules().afterLoss(levels.getOrDefault(species.id(), 1.0), usual));
        remember(x, z, levels);
    }

    private Map<String, Double> update(int x, int z, Region region, Map<WildSpecies, Integer> stock)
    {
        Map<String, Double> levels = rules().afterDays(region.levels, ticksSince(region) / (double) Level.TICKS_PER_DAY, stock, WildlifeEntities.species());
        remember(x, z, levels);
        return levels;
    }

    private void remember(int x, int z, Map<String, Double> levels)
    {
        if (levels.isEmpty())
            this.regions.remove(ChunkPos.asLong(x, z));
        else
            this.regions.put(ChunkPos.asLong(x, z), new Region(Map.copyOf(levels), this.level.getGameTime(), this.level.getDayTime()));
        setDirty();
    }

    /**
     * Sleeping moves only the time of day, and a stopped sun only the game's time, so whichever has moved
     * farther counts. Neither has if someone turned the clock back.
     */
    private long ticksSince(Region region)
    {
        return Math.max(0L, Math.max(this.level.getGameTime() - region.gameTime, this.level.getDayTime() - region.dayTime));
    }

    // ---- saving

    @Override
    public void write(CompoundTag tag)
    {
        PopulationRules rules = rules();
        ListTag list = new ListTag();
        this.regions.forEach((key, region) ->
        {
            // Without this, places that nobody ever visits again would stay in the file for ever.
            if (rules.isForgotten(region.levels, ticksSince(region) / (double) Level.TICKS_PER_DAY))
                return;
            CompoundTag entry = new CompoundTag();
            entry.putInt(X_TAG, ChunkPos.getX(key));
            entry.putInt(Z_TAG, ChunkPos.getZ(key));
            entry.putLong(GAME_TIME_TAG, region.gameTime);
            entry.putLong(DAY_TIME_TAG, region.dayTime);
            CompoundTag levels = new CompoundTag();
            region.levels.forEach(levels::putDouble);
            entry.put(LEVELS_TAG, levels);
            list.add(entry);
        });
        tag.put(REGIONS_TAG, list);
    }

    public static Populations load(ServerLevel level, CompoundTag tag)
    {
        Populations populations = new Populations(level);
        ListTag list = tag.getList(REGIONS_TAG, Tag.TAG_COMPOUND);
        for (int i = 0; i < list.size(); i++)
        {
            CompoundTag entry = list.getCompound(i);
            CompoundTag saved = entry.getCompound(LEVELS_TAG);
            Map<String, Double> levels = new HashMap<>();
            saved.getAllKeys().forEach(id -> levels.put(id, saved.getDouble(id)));
            populations.regions.put(ChunkPos.asLong(entry.getInt(X_TAG), entry.getInt(Z_TAG)), new Region(Map.copyOf(levels), entry.getLong(GAME_TIME_TAG), entry.getLong(DAY_TIME_TAG)));
        }
        return populations;
    }
}

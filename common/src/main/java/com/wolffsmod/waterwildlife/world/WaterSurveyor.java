package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.ecology.Ground;
import com.wolffsmod.waterwildlife.ecology.WaterKind;
import com.wolffsmod.waterwildlife.ecology.WaterSurvey;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.Holder;
import net.minecraft.core.QuartPos;
import net.minecraft.core.SectionPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.BiomeTags;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.tags.TagKey;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.biome.Biome;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.LiquidBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.level.material.FluidState;

import java.util.ArrayList;
import java.util.EnumSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Finds out what water a region has, and remembers it for a while. Never loads a chunk. */
final class WaterSurveyor
{
    private static final TagKey<Biome> SWAMP = TagKey.create(Registries.BIOME, WaterWildlife.id("is_swamp"));
    private static final TagKey<Biome> FROZEN_SEA = TagKey.create(Registries.BIOME, WaterWildlife.id("sea/frozen"));
    private static final TagKey<Biome> COLD_SEA = TagKey.create(Registries.BIOME, WaterWildlife.id("sea/cold"));
    private static final TagKey<Biome> LUKEWARM_SEA = TagKey.create(Registries.BIOME, WaterWildlife.id("sea/lukewarm"));
    private static final TagKey<Biome> WARM_SEA = TagKey.create(Registries.BIOME, WaterWildlife.id("sea/warm"));
    private static final TagKey<Biome> COLD_LAND = TagKey.create(Registries.BIOME, WaterWildlife.id("climate/cold"));
    private static final TagKey<Biome> TEMPERATE_LAND = TagKey.create(Registries.BIOME, WaterWildlife.id("climate/temperate"));
    private static final TagKey<Biome> WARM_LAND = TagKey.create(Registries.BIOME, WaterWildlife.id("climate/warm"));
    private static final TagKey<Biome> HOT_LAND = TagKey.create(Registries.BIOME, WaterWildlife.id("climate/hot"));
    /** Islands in the sky. The biome reaches down to the sea below them, but does not say so. */
    private static final TagKey<Biome> ABOVE_DEEP_SEA = TagKey.create(Registries.BIOME, WaterWildlife.id("above_deep_sea"));
    /** Water no animal can live in, such as hot springs. */
    private static final TagKey<Biome> LIFELESS = TagKey.create(Registries.BIOME, WaterWildlife.id("lifeless"));
    /** Long, because water rarely changes, but not for ever, because players dig ponds. */
    static final int VALID_TICKS = 6000;
    private static final int INCOMPLETE_VALID_TICKS = 60;
    static final int MAX_REMEMBERED = 512;
    private static final int DEEPEST_UNDER_ICE = 48;
    /** Below the top of the ground, in blocks: what is less deep may be a cellar or an overhanging bank. */
    private static final int CAVE_ROOF = 10;
    private static final int CLIMATE_RADIUS = 96;
    private static final int CLIMATE_STEP = 32;

    private final Map<Long, Entry> known = new HashMap<>();

    private record Entry(WaterSurvey survey, long expires, @Nullable Climate climate)
    {}

    WaterSurvey survey(ServerLevel level, int regionX, int regionZ)
    {
        long now = level.getGameTime();
        Entry last = this.known.get(ChunkPos.asLong(regionX, regionZ));
        if (last != null && isValid(last.expires, now))
            return last.survey;
        // A region with missing chunks is surveyed every few seconds, but its climate needs no chunks.
        Climate climate = last != null && last.climate != null && isValid(last.climate.expires, now) ? last.climate : null;
        if (this.known.size() >= MAX_REMEMBERED)
            this.known.clear();
        Entry entry = look(level, regionX * WaterSurvey.REGION_SIZE, regionZ * WaterSurvey.REGION_SIZE, now, climate);
        this.known.put(ChunkPos.asLong(regionX, regionZ), entry);
        return entry.survey;
    }

    /** The upper bound catches a clock that was set back. */
    static boolean isValid(long expires, long now)
    {
        return now < expires && expires - now <= VALID_TICKS;
    }

    private static Entry look(ServerLevel level, int fromX, int fromZ, long now, @Nullable Climate remembered)
    {
        List<WaterSurvey.Column> columns = new ArrayList<>();
        Map<LevelChunk, boolean[]> wetSections = new HashMap<>();
        boolean complete = true;
        for (int x = fromX + WaterSurvey.STEP / 2; x < fromX + WaterSurvey.REGION_SIZE; x += WaterSurvey.STEP)
        {
            for (int z = fromZ + WaterSurvey.STEP / 2; z < fromZ + WaterSurvey.REGION_SIZE; z += WaterSurvey.STEP)
            {
                LevelChunk chunk = level.getChunkSource().getChunkNow(x >> 4, z >> 4);
                if (chunk == null)
                {
                    complete = false;
                    continue;
                }
                int top = chunk.getHeight(Heightmap.Types.WORLD_SURFACE, x & 15, z & 15);
                Holder<Biome> biome = chunk.getNoiseBiome(QuartPos.fromBlock(x), QuartPos.fromBlock(top), QuartPos.fromBlock(z));
                if (biome.is(LIFELESS))
                    continue;
                boolean river = biome.is(BiomeTags.IS_RIVER);
                boolean ocean = biome.is(BiomeTags.IS_OCEAN);
                WaterSurvey.Column column = column(chunk, x, z, top, biome, river, ocean);
                if (column != null)
                    columns.add(column);
                // The caves below the sea floor belong to the sea, for which no animals of caves are known here.
                if (!ocean)
                    addCaves(chunk, x, z, wetSections.computeIfAbsent(chunk, WaterSurveyor::wetSections), columns);
            }
        }
        Climate climate = remembered;
        if (climate == null && !columns.isEmpty())
            climate = climate(level, fromX + WaterSurvey.REGION_SIZE / 2, fromZ + WaterSurvey.REGION_SIZE / 2, now);
        WaterSurvey survey = climate == null ? new WaterSurvey(columns, 0.0, 0.0) : new WaterSurvey(columns, climate.land, climate.sea);
        // A river also passes beaches with no sea in sight, and is no mouth there.
        if (climate != null && !climate.salt.isEmpty())
            survey = survey.withMouths(climate.salt, climate.rivers);
        return new Entry(survey, now + (complete ? VALID_TICKS : INCOMPLETE_VALID_TICKS), climate);
    }

    /** It never changes by itself, but reloading data packs can change the tags it follows from. */
    record Climate(double land, double sea, List<WaterSurvey.Place> salt, List<WaterSurvey.Place> rivers, long expires)
    {}

    /**
     * The temperatures of land and sea around a water. Every river biome but the frozen one has the
     * same temperature, in a desert as in a taiga, so the water's own biome says nothing.
     */
    static Climate climate(ServerLevel level, int centreX, int centreZ, long now)
    {
        double land = 0.0;
        int landSamples = 0;
        double sea = 0.0;
        int seaSamples = 0;
        double all = 0.0;
        int samples = 0;
        List<WaterSurvey.Place> salt = new ArrayList<>();
        List<WaterSurvey.Place> rivers = new ArrayList<>();
        for (int x = -CLIMATE_RADIUS; x <= CLIMATE_RADIUS; x += CLIMATE_STEP)
        {
            for (int z = -CLIMATE_RADIUS; z <= CLIMATE_RADIUS; z += CLIMATE_STEP)
            {
                Holder<Biome> biome = biome(level, centreX + x, centreZ + z);
                double temperature = landTemperature(biome);
                all += temperature;
                samples++;
                if (isSea(biome))
                {
                    // A dead sea says nothing about the living one beside it.
                    if (biome.is(LIFELESS))
                        continue;
                    sea += seaTemperature(biome);
                    seaSamples++;
                    salt.add(new WaterSurvey.Place(centreX + x, centreZ + z));
                }
                else if (biome.is(BiomeTags.IS_RIVER))
                {
                    rivers.add(new WaterSurvey.Place(centreX + x, centreZ + z));
                }
                else
                {
                    land += temperature;
                    landSamples++;
                }
            }
        }
        double average = all / samples;
        double landTemperature = landSamples > 0 ? land / landSamples : average;
        // Without a sea in sight, that of a beach is guessed by the land. No sea is as hot as a desert.
        return new Climate(landTemperature, seaSamples > 0 ? sea / seaSamples : Math.max(0.0, Math.min(landTemperature, 1.0)), salt, rivers, now + VALID_TICKS);
    }

    /**
     * This asks the world generator, which needs no chunks. It asks high up in the air, because at sea level under a
     * hill it would hear of a cave, whose temperature has nothing to do with the land above.
     */
    static Holder<Biome> biome(ServerLevel level, int x, int z)
    {
        return level.getUncachedNoiseBiome(QuartPos.fromBlock(x), QuartPos.fromBlock(level.getMaxBuildHeight() - 1), QuartPos.fromBlock(z));
    }

    static boolean isSea(Holder<Biome> biome)
    {
        return biome.is(BiomeTags.IS_OCEAN) || biome.is(ABOVE_DEEP_SEA);
    }

    /** Mostly the biome's own, but some biomes have one that does not fit what they stand for. */
    static double landTemperature(Holder<Biome> biome)
    {
        if (biome.is(COLD_LAND))
            return 0.25;
        if (biome.is(TEMPERATE_LAND))
            return 0.7;
        // Well above the limit of temperate species, so that some plains nearby do not let them in.
        if (biome.is(WARM_LAND))
            return 1.2;
        // As vanilla's savanna and desert.
        return biome.is(HOT_LAND) ? 2.0 : biome.value().getBaseTemperature();
    }

    /**
     * Vanilla's oceans, warm or cold, all have the same temperature as biomes, so tags tell them apart. Those of other
     * mods are recognised by the loaders' tags for hot and cold biomes, which our own include.
     */
    static double seaTemperature(Holder<Biome> biome)
    {
        if (biome.is(FROZEN_SEA))
            return 0.0;
        if (biome.is(COLD_SEA))
            return 0.25;
        if (biome.is(LUKEWARM_SEA))
            return 0.75;
        return biome.is(WARM_SEA) ? 1.0 : biome.value().getBaseTemperature();
    }

    @Nullable
    private static WaterSurvey.Column column(LevelChunk chunk, int x, int z, int top, Holder<Biome> biome, boolean river, boolean ocean)
    {
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos(x, top, z);
        boolean ice = false;
        boolean pads = false;
        // Ice and lily pads lie on top of water that is water all the same.
        for (int covers = 0; covers < 3 && !isWater(chunk, pos); covers++)
        {
            BlockState cover = chunk.getBlockState(pos);
            boolean isIce = cover.is(BlockTags.ICE);
            if (!isIce && !cover.is(Blocks.LILY_PAD))
                return null;
            ice |= isIce;
            pads |= !isIce;
            pos.move(0, -1, 0);
        }
        if (!isWater(chunk, pos))
            return null;
        int surface = pos.getY() + 1;
        int depth;
        if (ice)
        {
            // The map of the sea floor takes ice for the floor, so this one has to be sounded.
            for (depth = 0; depth < DEEPEST_UNDER_ICE && isWater(chunk, pos); depth++)
                pos.move(0, -1, 0);
        }
        else
        {
            depth = surface - 1 - chunk.getHeight(Heightmap.Types.OCEAN_FLOOR, x & 15, z & 15);
        }
        if (depth < 1)
            return null;
        // A pond on such an island is no sea.
        boolean belowIslands = biome.is(ABOVE_DEEP_SEA) && surface <= chunk.getLevel().getSeaLevel();
        return new WaterSurvey.Column(x, z, surface, depth,
            WaterKind.of(river, biome.is(SWAMP), biome.is(BiomeTags.IS_BEACH), ocean || belowIslands, biome.is(BiomeTags.IS_DEEP_OCEAN) || belowIslands, depth),
            ground(chunk, pos.set(x, surface - depth, z), pads));
    }

    /** What covers the bottom at this place, which is the lowest block of water. */
    private static Set<Ground> ground(LevelChunk chunk, BlockPos.MutableBlockPos pos, boolean pads)
    {
        Set<Ground> ground = EnumSet.noneOf(Ground.class);
        if (pads)
            ground.add(Ground.PLANTS);
        BlockState above = chunk.getBlockState(pos);
        if (above.is(BlockTags.CORALS) || above.is(BlockTags.WALL_CORALS) || above.is(Blocks.SEA_PICKLE))
            ground.add(Ground.CORAL);
        else if (isWater(chunk, pos) && !(above.getBlock() instanceof LiquidBlock))
            ground.add(Ground.PLANTS);
        BlockState floor = chunk.getBlockState(pos.move(0, -1, 0));
        if (floor.is(BlockTags.CORAL_BLOCKS))
            ground.add(Ground.CORAL);
        else if (floor.is(Blocks.MANGROVE_ROOTS))
            ground.add(Ground.PLANTS);
        else
            ground.add(floor.is(BlockTags.SAND) || floor.is(BlockTags.DIRT) || floor.is(Blocks.CLAY) ? Ground.SOFT : Ground.ROCK);
        return ground;
    }

    /** Which sections hold any water. That spares looking at each block of the many that do not. */
    private static boolean[] wetSections(LevelChunk chunk)
    {
        LevelChunkSection[] sections = chunk.getSections();
        boolean[] wet = new boolean[sections.length];
        for (int i = 0; i < sections.length; i++)
            wet[i] = !sections[i].hasOnlyAir() && sections[i].maybeHas(state -> state.getFluidState().is(FluidTags.WATER));
        return wet;
    }

    /** Adds every pool under the ground at this place, of which there may be several, one below the other. */
    private static void addCaves(LevelChunk chunk, int x, int z, boolean[] wetSections, List<WaterSurvey.Column> columns)
    {
        int ground = chunk.getHeight(Heightmap.Types.OCEAN_FLOOR, x & 15, z & 15);
        int bottom = chunk.getMinBuildHeight();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos(x, ground - CAVE_ROOF, z);
        while (pos.getY() >= bottom)
        {
            int section = chunk.getSectionIndex(pos.getY());
            if (!wetSections[section])
            {
                pos.setY(SectionPos.sectionToBlockCoord(chunk.getSectionYFromSectionIndex(section)) - 1);
                continue;
            }
            if (!isWater(chunk, pos))
            {
                pos.move(0, -1, 0);
                continue;
            }
            int surface = pos.getY() + 1;
            boolean isPool = isPool(chunk, pos) && chunk.getLevel().getBrightness(LightLayer.SKY, pos) == 0;
            while (pos.getY() >= bottom && isWater(chunk, pos))
                pos.move(0, -1, 0);
            if (isPool)
                columns.add(new WaterSurvey.Column(x, z, surface, surface - 1 - pos.getY(), WaterKind.CAVE));
        }
    }

    /** Whether the water stands still here and to all four sides. A spring that runs down a wall is no place to live. */
    private static boolean isPool(LevelChunk chunk, BlockPos pos)
    {
        // Columns lie two blocks or more from the edge of their chunk, so all of these are in it.
        return chunk.getFluidState(pos).isSource() && Direction.Plane.HORIZONTAL.stream().allMatch(side ->
        {
            FluidState beside = chunk.getFluidState(pos.relative(side));
            return beside.is(FluidTags.WATER) && beside.isSource();
        });
    }

    /** Whether this place lies under the ground, as the caves do that are surveyed. */
    static boolean isUnderground(ServerLevel level, BlockPos pos)
    {
        return level.getHeight(Heightmap.Types.OCEAN_FLOOR, pos.getX(), pos.getZ()) - pos.getY() >= CAVE_ROOF && level.getBrightness(LightLayer.SKY, pos) == 0;
    }

    private static boolean isWater(LevelChunk chunk, BlockPos pos)
    {
        return chunk.getFluidState(pos).is(FluidTags.WATER);
    }
}

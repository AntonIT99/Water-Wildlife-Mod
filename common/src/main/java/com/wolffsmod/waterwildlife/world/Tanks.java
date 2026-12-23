package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.WaterWildlife;
import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import com.wolffsmod.waterwildlife.aquarium.AquariumEntity;
import com.wolffsmod.waterwildlife.biology.SpawningPlace;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.Registries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.tags.FluidTags;
import net.minecraft.tags.TagKey;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;

import it.unimi.dsi.fastutil.longs.LongArrayList;
import it.unimi.dsi.fastutil.longs.LongOpenHashSet;

/**
 * Finds the walls of the waters that kept fish live in, and remembers them for a while. Only a fish that somebody put there
 * asks, so waters with nothing but wild ones cost nothing.
 */
public final class Tanks
{
    private static final Map<ServerLevel, Tanks> TANKS = new WeakHashMap<>();
    private static final Map<SpawningPlace, TagKey<Block>> PLACES = new EnumMap<>(
        Map.of(SpawningPlace.PLANTS, tag("spawning/plants"), SpawningPlace.BOTTOM, tag("spawning/bottom"), SpawningPlace.ROCK, tag("spawning/rock")));
    private static final TagKey<Block> WARMS = tag("warms_tank");
    private static final TagKey<Block> COOLS = tag("cools_tank");
    /** Short enough that a player who builds sees it work. */
    private static final int VALID_TICKS = 200;
    /** An open water is large, and stays one. */
    private static final int OPEN_VALID_TICKS = 2400;
    private static final int MOST_REMEMBERED = 256;
    /** Magma may lie behind the glass or under the gravel. */
    private static final int HEAT_REACH = 2;

    private final List<Tank> tanks = new ArrayList<>();
    private final Map<Long, WaterSurveyor.Climate> climates = new HashMap<>();

    private Tanks()
    {}

    private static TagKey<Block> tag(String name)
    {
        return TagKey.create(Registries.BLOCK, WaterWildlife.id(name));
    }

    public static Tanks of(ServerLevel level)
    {
        return TANKS.computeIfAbsent(level, key -> new Tanks());
    }

    /** The tank at this place, or null if there is no water or if part of it is not loaded. */
    @Nullable
    public Tank at(ServerLevel level, BlockPos pos)
    {
        long now = level.getGameTime();
        this.tanks.removeIf(tank -> now < tank.measured() || now - tank.measured() > (tank.isOpen() ? OPEN_VALID_TICKS : VALID_TICKS));
        for (Tank tank : this.tanks)
            if (tank.contains(pos))
                return tank;
        Tank tank = isWater(level, pos) ? measure(level, pos, now) : null;
        if (tank == null)
            return null;
        if (this.tanks.size() >= MOST_REMEMBERED)
            this.tanks.clear();
        this.tanks.add(tank);
        return tank;
    }

    /** Measures anew when next asked, for tests and after a change of the config. */
    public void forget()
    {
        this.tanks.clear();
        this.climates.clear();
    }

    /** Measures the water at this place anew when next asked, because somebody has changed it. */
    public void forget(BlockPos pos)
    {
        this.tanks.removeIf(tank -> tank.contains(pos));
    }

    @Nullable
    private Tank measure(ServerLevel level, BlockPos start, long now)
    {
        int largest = WildlifeConfig.largestTank();
        LongOpenHashSet water = new LongOpenHashSet();
        LongArrayList cells = new LongArrayList();
        Map<SpawningPlace, List<BlockPos>> places = new EnumMap<>(SpawningPlace.class);
        boolean glass = level.getBlockState(start).getBlock() instanceof AquariumBlock;
        List<BlockPos> feeders = new ArrayList<>();
        int warm = 0;
        int cold = 0;
        LongOpenHashSet felt = new LongOpenHashSet();
        water.add(start.asLong());
        cells.add(start.asLong());
        BlockPos.MutableBlockPos beside = new BlockPos.MutableBlockPos();
        for (int i = 0; i < cells.size(); i++)
        {
            BlockPos cell = BlockPos.of(cells.getLong(i));
            BlockState content = level.getBlockState(cell);
            note(places, SpawningPlace.PLANTS, content, cell);
            note(places, SpawningPlace.ROCK, content, cell);
            boolean isAquarium = content.getBlock() instanceof AquariumBlock;
            if (isAquarium && level.getBlockEntity(cell) instanceof AquariumEntity furnished)
            {
                for (SpawningPlace place : PLACES.keySet())
                {
                    note(places, place, furnished.ground(), cell);
                    note(places, place, furnished.decoration(), cell);
                }
                if (!furnished.isEmpty())
                    feeders.add(cell);
            }
            for (Direction side : Direction.values())
            {
                beside.setWithOffset(cell, side);
                if (water.contains(beside.asLong()))
                    continue;
                if (!level.isLoaded(beside))
                    return null;
                if (isWater(level, beside) && isOpenTowards(content, side, level.getBlockState(beside)))
                {
                    if (cells.size() >= largest)
                        return new Tank(water, cells.toLongArray(), true, Map.of(), climate(level, start, now), 0, 0, now, glass, feeders);
                    water.add(beside.asLong());
                    cells.add(beside.asLong());
                    continue;
                }
                BlockState wall = level.getBlockState(beside);
                // What lies outside an aquarium is behind its glass.
                if (!isAquarium)
                {
                    note(places, SpawningPlace.PLANTS, wall, cell);
                    note(places, SpawningPlace.ROCK, wall, cell);
                    if (side == Direction.DOWN)
                        note(places, SpawningPlace.BOTTOM, wall, cell);
                }
                for (int distance = 1; distance <= HEAT_REACH; distance++)
                {
                    // Several blocks of water can touch the same one, which counts once.
                    if (felt.add(beside.asLong()) && level.isLoaded(beside))
                    {
                        BlockState near = level.getBlockState(beside);
                        warm += near.is(WARMS) ? 1 : 0;
                        cold += near.is(COOLS) ? 1 : 0;
                    }
                    beside.move(side);
                }
            }
        }
        return new Tank(water, cells.toLongArray(), false, places, climate(level, start, now), warm, cold, now, glass, feeders);
    }

    private static void note(Map<SpawningPlace, List<BlockPos>> places, SpawningPlace place, BlockState state, BlockPos cell)
    {
        if (!state.is(PLACES.get(place)))
            return;
        List<BlockPos> known = places.computeIfAbsent(place, key -> new ArrayList<>());
        if (known.isEmpty() || !known.get(known.size() - 1).equals(cell))
            known.add(cell);
    }

    /** Whether no glass of an aquarium stands between two blocks of water. */
    private static boolean isOpenTowards(BlockState from, Direction side, BlockState to)
    {
        if (from.getBlock() instanceof AquariumBlock)
            return AquariumBlock.isJoined(from, side);
        return !(to.getBlock() instanceof AquariumBlock);
    }

    /** Water that a fish can swim through. A waterlogged fence is part of the wall. */
    private static boolean isWater(ServerLevel level, BlockPos pos)
    {
        BlockState state = level.getBlockState(pos);
        if (state.getBlock() instanceof AquariumBlock)
            return state.getValue(AquariumBlock.FILLED);
        return state.getFluidState().is(FluidTags.WATER) && state.getCollisionShape(level, pos).isEmpty();
    }

    private WaterSurveyor.Climate climate(ServerLevel level, BlockPos pos, long now)
    {
        this.climates.values().removeIf(climate -> !WaterSurveyor.isValid(climate.expires(), now));
        // Not finer than the climate itself is asked for, so that neighbouring tanks share it.
        int x = pos.getX() >> 5;
        int z = pos.getZ() >> 5;
        return this.climates.computeIfAbsent(ChunkPos.asLong(x, z), key -> WaterSurveyor.climate(level, (x << 5) + 16, (z << 5) + 16, now));
    }
}

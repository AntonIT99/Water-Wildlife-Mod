package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.aquarium.AquariumBlock;
import com.wolffsmod.waterwildlife.aquarium.AquariumEntity;
import com.wolffsmod.waterwildlife.biology.SpawningPlace;
import com.wolffsmod.waterwildlife.ecology.TankRules;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import it.unimi.dsi.fastutil.longs.Long2IntMap;
import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap;
import it.unimi.dsi.fastutil.longs.LongArrays;
import it.unimi.dsi.fastutil.longs.LongSet;

/**
 * A body of water with walls around it, as it was when last measured. All fish in it share one. Of a water that is too large
 * for a tank only a part is known, and nothing but that it is open.
 */
public final class Tank
{
    /** Between a fish and the glass, in blocks, besides the length of its body. */
    private static final double GAP = 0.03;
    /** The front half of a fish that stops, and a little more because it glides. */
    private static final double BODY = 0.6;
    /** How far below the top of its block still water stands. */
    private static final double SURFACE = 0.12;

    /** Whoever needs more room to turn does not live in tanks. */
    private static final int WIDEST = 6;

    private final LongSet water;
    private final long[] cells;
    private final Map<SpawningPlace, List<BlockPos>> places;
    private final AABB bounds;
    private final boolean open;
    private final double longest;
    private final double landTemperature;
    private final double seaTemperature;
    private final int warm;
    private final int cold;
    private final long measured;
    /** Whether it is an aquarium, whose glass and ground take a little of the blocks themselves. */
    private final boolean glass;
    private final List<BlockPos> feeders;
    /** The cells in which a square of water this many blocks wide lies, by that width. Worked out when a large fish asks. */
    private final Map<Integer, long[]> wide = new HashMap<>();

    Tank(LongSet water, long[] cells, boolean open, Map<SpawningPlace, List<BlockPos>> places, WaterSurveyor.Climate climate, int warm, int cold, long measured, boolean glass, List<BlockPos> feeders)
    {
        this.glass = glass;
        this.feeders = feeders;
        this.water = water;
        this.cells = cells;
        this.open = open;
        this.places = places;
        this.landTemperature = climate.land();
        this.seaTemperature = climate.sea();
        this.warm = warm;
        this.cold = cold;
        this.measured = measured;
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int[] from = {Integer.MAX_VALUE, Integer.MAX_VALUE, Integer.MAX_VALUE};
        int[] to = {Integer.MIN_VALUE, Integer.MIN_VALUE, Integer.MIN_VALUE};
        int stretch = 0;
        for (long cell : cells)
        {
            pos.set(cell);
            for (Direction.Axis axis : Direction.Axis.values())
            {
                from[axis.ordinal()] = Math.min(from[axis.ordinal()], pos.get(axis));
                to[axis.ordinal()] = Math.max(to[axis.ordinal()], pos.get(axis) + 1);
            }
            if (!open)
                stretch = Math.max(stretch, Math.max(stretchFrom(cell, Direction.EAST), stretchFrom(cell, Direction.SOUTH)));
        }
        this.bounds = new AABB(from[0], from[1], from[2], to[0], to[1], to[2]);
        this.longest = open ? Double.POSITIVE_INFINITY : stretch;
    }

    private int stretchFrom(long cell, Direction way)
    {
        if (this.water.contains(BlockPos.offset(cell, way.getOpposite())))
            return 0;
        int length = 0;
        for (long at = cell; this.water.contains(at); at = BlockPos.offset(at, way))
            length++;
        return length;
    }

    // ---- what it is like

    /** Whether it is no tank but a large water, or part of one. */
    public boolean isOpen()
    {
        return this.open;
    }

    long measured()
    {
        return this.measured;
    }

    public boolean contains(BlockPos pos)
    {
        return this.water.contains(pos.asLong());
    }

    /** In blocks of water. */
    public double volume()
    {
        return this.open ? Double.POSITIVE_INFINITY : this.cells.length;
    }

    /** The longest straight way through the water, in blocks. */
    public double longest()
    {
        return this.longest;
    }

    public double temperature(boolean sea)
    {
        return TankRules.temperature(sea ? this.seaTemperature : this.landTemperature, sea, this.warm, this.cold);
    }

    /** Everyone in it that somebody put there, or that was born here. */
    public List<WildAnimal> fish(ServerLevel level)
    {
        return level.getEntitiesOfClass(WildAnimal.class, this.bounds, fish -> fish.isAlive() && !fish.isSettled() && contains(fish.blockPosition()));
    }

    public boolean offers(SpawningPlace place)
    {
        return place == SpawningPlace.OPEN_WATER || this.places.containsKey(place);
    }

    /** Somewhere in the water to spawn, or null if it does not offer such a place. */
    @Nullable
    public BlockPos spawningPlace(SpawningPlace place, RandomSource random)
    {
        List<BlockPos> all = this.places.get(place);
        if (all != null)
            return all.get(random.nextInt(all.size()));
        return place == SpawningPlace.OPEN_WATER ? BlockPos.of(this.cells[random.nextInt(this.cells.length)]) : null;
    }

    // ---- food

    /** Lets a morsel that this fish likes fall into the water from the food kept in an aquarium, unless there is one already. */
    public void feed(ServerLevel level, WildAnimal fish)
    {
        if (this.feeders.isEmpty() || !level.getEntitiesOfClass(ItemEntity.class, this.bounds, item -> fish.keeping().likes(item.getItem()) && contains(item.blockPosition())).isEmpty())
            return;
        for (BlockPos pos : this.feeders)
        {
            if (!(level.getBlockEntity(pos) instanceof AquariumEntity feeder) || !fish.keeping().likes(feeder.food()))
                continue;
            BlockPos.MutableBlockPos top = fish.blockPosition().mutable();
            while (contains(top.above()))
                top.move(Direction.UP);
            Vec3 place = Vec3.atBottomCenterOf(top).add(0.0, 0.7, 0.0);
            level.addFreshEntity(new ItemEntity(level, place.x, place.y, place.z, feeder.food().split(1), 0.0, 0.0, 0.0));
            feeder.setChanged();
            return;
        }
    }

    // ---- ways through it

    /**
     * The cells where a fish has room to turn round, or the widest there are if it has that nowhere. So a pike keeps out of a
     * tunnel that small fish swim through.
     */
    private long[] cellsFor(WildAnimal fish)
    {
        double width = 2.0 * (BODY * fish.bodyLength() + GAP + side());
        if (width <= 1.0 || this.open)
            return this.cells;
        return this.wide.computeIfAbsent(Math.min(Mth.ceil(width), WIDEST), needed ->
        {
            Long2IntMap widths = widths(needed);
            int most = widths.values().intStream().max().orElse(1);
            return Arrays.stream(this.cells).filter(cell -> widths.get(cell) == most).toArray();
        });
    }

    /** For each cell the side of the largest level square of water that it is part of, up to a limit. */
    private Long2IntMap widths(int limit)
    {
        long[] sorted = this.cells.clone();
        // From the far corner on, so that the three neighbours of a cell are known before itself.
        LongArrays.quickSort(sorted,
            (one, other) -> BlockPos.getX(one) != BlockPos.getX(other) ? Integer.compare(BlockPos.getX(other), BlockPos.getX(one)) : Integer.compare(BlockPos.getZ(other), BlockPos.getZ(one)));
        Long2IntMap from = new Long2IntOpenHashMap();
        Long2IntMap widths = new Long2IntOpenHashMap();
        for (long cell : sorted)
        {
            long east = BlockPos.offset(cell, Direction.EAST);
            int side = Math.min(limit, 1 + Math.min(from.get(east), Math.min(from.get(BlockPos.offset(cell, Direction.SOUTH)), from.get(BlockPos.offset(east, Direction.SOUTH)))));
            from.put(cell, side);
            for (int x = 0; x < side; x++)
                for (int z = 0; z < side; z++)
                    widths.mergeInt(BlockPos.offset(cell, x, 0, z), side, Math::max);
        }
        return widths;
    }

    private double side()
    {
        return this.glass ? AquariumBlock.GLASS / 16.0 : 0.0;
    }

    private double ground()
    {
        return this.glass ? AquariumBlock.GROUND / 16.0 : 0.0;
    }

    /** Anywhere in it where this fish does not touch the glass. */
    public Vec3 somewhere(WildAnimal fish)
    {
        RandomSource random = fish.getRandom();
        long[] room = cellsFor(fish);
        BlockPos cell = BlockPos.of(room[random.nextInt(room.length)]);
        Vec3 place = new Vec3(cell.getX() + random.nextDouble(), cell.getY() + random.nextDouble(), cell.getZ() + random.nextDouble());
        return fit(fish, Vec3.atCenterOf(cell), place);
    }

    /** Anywhere on its floor. */
    public Vec3 somewhereOnFloor(WildAnimal fish)
    {
        long[] room = cellsFor(fish);
        BlockPos.MutableBlockPos cell = BlockPos.of(room[fish.getRandom().nextInt(room.length)]).mutable();
        while (contains(cell.below()))
            cell.move(0, -1, 0);
        double x = cell.getX() + fish.getRandom().nextDouble();
        double z = cell.getZ() + fish.getRandom().nextDouble();
        Vec3 place = fit(fish, Vec3.atCenterOf(cell), new Vec3(x, cell.getY(), z));
        return new Vec3(place.x, cell.getY() + ground() + 0.05, place.z);
    }

    /**
     * The place nearest to that one where the fish has room to stop and turn, reached along the three axes from a place in the
     * water. In a tank narrower than the fish that is the middle.
     */
    public Vec3 fit(WildAnimal fish, Vec3 from, Vec3 to)
    {
        if (!contains(BlockPos.containing(from)))
            return from;
        double body = BODY * fish.bodyLength() + GAP + side();
        double x = along(from, Direction.Axis.X, to.x, body, body);
        double z = along(new Vec3(x, from.y, from.z), Direction.Axis.Z, to.z, body, body);
        double y = along(new Vec3(x, from.y, z), Direction.Axis.Y, to.y, GAP + ground(), fish.getBbHeight() + SURFACE + GAP);
        return new Vec3(x, y, z);
    }

    private double along(Vec3 from, Direction.Axis axis, double to, double before, double behind)
    {
        BlockPos.MutableBlockPos pos = BlockPos.containing(from).mutable();
        int start = pos.get(axis);
        double lowest = lastOf(pos, axis, start, -1, to - before);
        double highest = lastOf(pos, axis, start, 1, to + behind) + 1.0;
        if (highest - lowest <= before + behind)
            return Mth.lerp(before / (before + behind), lowest, highest);
        return Mth.clamp(to, lowest + before, highest - behind);
    }

    /** The last block of water from a start in one direction, not farther than needed. */
    private int lastOf(BlockPos.MutableBlockPos pos, Direction.Axis axis, int start, int step, double needed)
    {
        Direction way = Direction.fromAxisAndDirection(axis, step > 0 ? Direction.AxisDirection.POSITIVE : Direction.AxisDirection.NEGATIVE);
        int reached = start;
        long at = BlockPos.offset(pos.asLong(), way);
        while (this.water.contains(at) && (needed - reached) * step > -1.0)
        {
            reached += step;
            at = BlockPos.offset(at, way);
        }
        return reached;
    }

    /** Whether nothing but water lies between two places. */
    public boolean isClear(Vec3 from, Vec3 to)
    {
        Vec3 way = to.subtract(from);
        int steps = Mth.ceil(way.length() / 0.25);
        for (int i = 1; i <= steps; i++)
            if (!contains(BlockPos.containing(from.add(way.scale(i / (double) steps)))))
                return false;
        return true;
    }
}

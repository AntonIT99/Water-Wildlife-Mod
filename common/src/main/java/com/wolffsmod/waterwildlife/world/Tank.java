package com.wolffsmod.waterwildlife.world;

import com.wolffsmod.waterwildlife.biology.SpawningPlace;
import com.wolffsmod.waterwildlife.ecology.TankRules;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.List;
import java.util.Map;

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

    Tank(LongSet water, long[] cells, boolean open, Map<SpawningPlace, List<BlockPos>> places, WaterSurveyor.Climate climate, int warm, int cold, long measured)
    {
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
    public List<WildFish> fish(ServerLevel level)
    {
        return level.getEntitiesOfClass(WildFish.class, this.bounds, fish -> fish.isAlive() && !fish.isSettled() && contains(fish.blockPosition()));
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

    // ---- ways through it

    /** Anywhere in it where this fish does not touch the glass. */
    public Vec3 somewhere(WildFish fish)
    {
        RandomSource random = fish.getRandom();
        BlockPos cell = BlockPos.of(this.cells[random.nextInt(this.cells.length)]);
        Vec3 place = new Vec3(cell.getX() + random.nextDouble(), cell.getY() + random.nextDouble(), cell.getZ() + random.nextDouble());
        return fit(fish, Vec3.atCenterOf(cell), place);
    }

    /** Anywhere on its floor. */
    public Vec3 somewhereOnFloor(WildFish fish)
    {
        BlockPos.MutableBlockPos cell = BlockPos.of(this.cells[fish.getRandom().nextInt(this.cells.length)]).mutable();
        while (contains(cell.below()))
            cell.move(0, -1, 0);
        double x = cell.getX() + fish.getRandom().nextDouble();
        double z = cell.getZ() + fish.getRandom().nextDouble();
        Vec3 place = fit(fish, Vec3.atCenterOf(cell), new Vec3(x, cell.getY(), z));
        return new Vec3(place.x, cell.getY() + 0.05, place.z);
    }

    /**
     * The place nearest to that one where the fish has room to stop and turn, reached along the three axes from a place in the
     * water. In a tank narrower than the fish that is the middle.
     */
    public Vec3 fit(WildFish fish, Vec3 from, Vec3 to)
    {
        if (!contains(BlockPos.containing(from)))
            return from;
        double body = BODY * fish.bodyLength() + GAP;
        double x = along(from, Direction.Axis.X, to.x, body, body);
        double z = along(new Vec3(x, from.y, from.z), Direction.Axis.Z, to.z, body, body);
        double y = along(new Vec3(x, from.y, z), Direction.Axis.Y, to.y, GAP, fish.getBbHeight() + SURFACE + GAP);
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

package com.wolffsmod.waterwildlife.aquarium;

import com.wolffsmod.waterwildlife.world.Tanks;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.animal.WaterAnimal;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.BlockGetter;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BooleanProperty;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayDeque;
import java.util.Deque;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;

/** What concerns all blocks of an aquarium at once. */
public final class Aquariums
{
    /** Far more than anyone builds, and few enough that one bucket of water never stops the game. */
    private static final int MOST_BLOCKS = 32768;
    private static final double STEP = 0.05;
    private static final double REACH = 6.0;

    private Aquariums()
    {}

    /** All blocks that are one with this one, itself first. */
    public static Set<BlockPos> blocks(BlockGetter level, BlockPos start)
    {
        Set<BlockPos> found = new LinkedHashSet<>();
        Deque<BlockPos> open = new ArrayDeque<>();
        found.add(start.immutable());
        open.add(start.immutable());
        while (!open.isEmpty() && found.size() < MOST_BLOCKS)
        {
            BlockPos pos = open.remove();
            BlockState state = level.getBlockState(pos);
            if (!(state.getBlock() instanceof AquariumBlock))
                continue;
            for (Direction side : Direction.values())
            {
                BlockPos next = pos.relative(side);
                if (AquariumBlock.isJoined(state, side) && found.add(next))
                    open.add(next);
            }
        }
        return found;
    }

    /** Fills or empties, lights or darkens a whole aquarium. */
    public static void set(Level level, BlockPos start, BooleanProperty property, boolean value)
    {
        for (BlockPos pos : blocks(level, start))
        {
            BlockState state = level.getBlockState(pos);
            // All neighbours are told the same, and one that has only just been placed is not known to them yet.
            if (state.getBlock() instanceof AquariumBlock && state.getValue(property) != value)
                level.setBlock(pos, state.setValue(property, value), Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE);
        }
        changed(level, start);
    }

    /** Has to be called when an aquarium is no longer what its fish know. */
    static void changed(Level level, BlockPos pos)
    {
        if (level instanceof ServerLevel server)
            Tanks.of(server).forget(pos);
    }

    // ---- who is in it

    /** Everything that lives in the water of these blocks. */
    static List<Mob> animals(Level level, Set<BlockPos> blocks)
    {
        AABB bounds = null;
        for (BlockPos pos : blocks)
            bounds = bounds == null ? new AABB(pos) : bounds.minmax(new AABB(pos));
        return bounds == null ? List.of() : level.getEntitiesOfClass(Mob.class, bounds, mob -> livesInWater(mob) && blocks.contains(mob.blockPosition()));
    }

    static boolean livesInWater(Mob mob)
    {
        // By its kind as well: since 1.21 a tag decides who can breathe, and other mods' fish are often missing there.
        return mob.isAlive() && (mob instanceof WaterAnimal || mob.canBreatheUnderwater());
    }

    /** Lets those in a block that is being taken away slip into the rest of the tank. */
    static void rescue(Level level, BlockPos pos, BlockState old)
    {
        Direction way = null;
        for (Direction side : List.of(Direction.NORTH, Direction.SOUTH, Direction.WEST, Direction.EAST, Direction.DOWN, Direction.UP))
        {
            if (way == null && AquariumBlock.isJoined(old, side) && !level.getFluidState(pos.relative(side)).isEmpty())
                way = side;
        }
        if (way == null)
            return;
        Vec3 refuge = Vec3.atCenterOf(pos.relative(way));
        for (Mob mob : level.getEntitiesOfClass(Mob.class, new AABB(pos), mob -> livesInWater(mob) && mob.blockPosition().equals(pos)))
            mob.moveTo(refuge.x, refuge.y - 0.5 * mob.getBbHeight(), refuge.z, mob.getYRot(), mob.getXRot());
    }

    // ---- where someone points

    /**
     * The block of an aquarium on whose bottom something lands that a player lets go of through the glass: where their view meets
     * the bottom, or below where it ends.
     */
    static BlockPos floorAt(Level level, BlockPos clicked, Vec3 hit, Player player)
    {
        Vec3 step = player.getLookAngle().scale(STEP);
        BlockPos at = clicked;
        for (Vec3 point = hit.add(step); point.distanceTo(hit) < REACH; point = point.add(step))
        {
            BlockPos next = BlockPos.containing(point);
            if (next.equals(at))
                continue;
            Direction way = Direction.fromDelta(next.getX() - at.getX(), next.getY() - at.getY(), next.getZ() - at.getZ());
            BlockState state = level.getBlockState(at);
            // Exactly through an edge there is no such direction, and either side of it is as good.
            if (way == null || !(state.getBlock() instanceof AquariumBlock) || !AquariumBlock.isJoined(state, way))
                break;
            at = next;
        }
        return bottomOf(level, at);
    }

    static BlockPos bottomOf(Level level, BlockPos pos)
    {
        BlockPos at = pos;
        while (level.getBlockState(at).getBlock() instanceof AquariumBlock && AquariumBlock.isJoined(level.getBlockState(at), Direction.DOWN))
            at = at.below();
        return at;
    }

    /** The outer side of a block that someone clicked on, from either side of the glass, or null. */
    @Nullable
    static Direction paneAt(BlockState state, Direction face, BlockPos pos, Vec3 hit)
    {
        if (!AquariumBlock.isJoined(state, face) && face != Direction.UP && depth(face, pos, hit) < 0.01)
            return face;
        Direction behind = face.getOpposite();
        return !AquariumBlock.isJoined(state, behind) && behind != Direction.UP && depth(behind, pos, hit) < AquariumBlock.GROUND / 16.0 + 0.01 ? behind : null;
    }

    /** How far below one side of a block a place in it lies. */
    private static double depth(Direction side, BlockPos pos, Vec3 place)
    {
        double along = place.get(side.getAxis()) - pos.get(side.getAxis());
        return side.getAxisDirection() == Direction.AxisDirection.POSITIVE ? 1.0 - along : along;
    }

    /** Whether a block belongs to a part of an aquarium that is two blocks wide, deep and high, so that a person fits in. */
    static boolean isRoomy(BlockGetter level, BlockPos pos)
    {
        for (int corner = 0; corner < 8; corner++)
            if (isCube(level, pos.offset(-(corner & 1), -(corner >> 1 & 1), -(corner >> 2 & 1))))
                return true;
        return false;
    }

    private static boolean isCube(BlockGetter level, BlockPos lowest)
    {
        for (BlockPos pos : BlockPos.betweenClosed(lowest, lowest.offset(1, 1, 1)))
        {
            BlockState state = level.getBlockState(pos);
            if (!(state.getBlock() instanceof AquariumBlock) || !AquariumBlock.isJoined(state, pos.getX() == lowest.getX() ? Direction.EAST : Direction.WEST)
                || !AquariumBlock.isJoined(state, pos.getY() == lowest.getY() ? Direction.UP : Direction.DOWN)
                || !AquariumBlock.isJoined(state, pos.getZ() == lowest.getZ() ? Direction.SOUTH : Direction.NORTH))
                return false;
        }
        return true;
    }
}

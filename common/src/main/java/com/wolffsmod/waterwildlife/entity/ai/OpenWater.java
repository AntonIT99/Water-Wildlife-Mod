package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimLevel;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

/**
 * Finds room for animals that are much longer than a block. The game only knows the box in their middle, so this looks at
 * the water along the whole body.
 */
public final class OpenWater
{
    /** Blocks between two places that are looked at. Rocks narrower than this do not stop a whale. */
    private static final double STEP = 2.0;
    private static final double SHORTEST_WAY = 14.0;
    private static final double LONGEST_WAY = 36.0;
    /** Rise or fall of a way for each block of its length. */
    private static final double STEEPEST = 0.3;
    private static final int WAYS_COMPARED = 10;
    /** Degrees by which it usually changes its course, and by how much more with every way that was blocked. */
    private static final double BEND = 25.0;
    private static final double WIDER_BEND = 16.0;
    /** Water it leaves above itself and below, in blocks. */
    private static final double MARGIN = 1.0;
    private static final int DEEPEST_LOOK = 48;
    /** The part of a way to a prey that has to be clear: the back may come out of the water there. */
    private static final double MOSTLY = 0.8;

    private OpenWater()
    {}

    static boolean isWater(Level level, BlockPos pos)
    {
        // Asking about a block in a chunk that is not there would load it.
        return level.isLoaded(pos) && level.getFluidState(pos).is(FluidTags.WATER);
    }

    /** Whether the whole animal is in the water if it is here and points this way, in degrees. */
    public static boolean fits(WildAnimal animal, Vec3 at, float yaw)
    {
        Vec3 along = Vec3.directionFromRotation(0.0F, yaw).scale(0.5 * animal.bodyLength());
        Vec3 middle = at.add(0.0, 0.5 * animal.getBbHeight(), 0.0);
        return clearShare(animal, middle.subtract(along), middle.add(along)) >= 1.0;
    }

    /** A place some way off to which it can swim with its whole body, rather ahead than behind, or away from a threat. The one with the clearest way, or null. */
    @Nullable
    static Vec3 findWay(WildFish fish, @Nullable Vec3 threat)
    {
        RandomSource random = fish.getRandom();
        double half = 0.5 * fish.bodyLength();
        Vec3 middle = fish.position().add(0.0, 0.5 * fish.getBbHeight(), 0.0);
        float course = threat == null ? fish.getYRot() : (float) (Mth.atan2(middle.z - threat.z, middle.x - threat.x) * Mth.RAD_TO_DEG) - 90.0F;
        Vec3 best = null;
        double clearest = 0.0;
        for (int i = 0; i < WAYS_COMPARED && clearest < 1.0; i++)
        {
            Vec3 ahead = Vec3.directionFromRotation(0.0F, course + (float) (random.nextGaussian() * (BEND + i * WIDER_BEND)));
            double distance = Mth.lerp(random.nextDouble(), SHORTEST_WAY, LONGEST_WAY);
            Vec3 place = atItsDepth(fish, middle, middle.add(ahead.scale(distance)));
            if (place == null)
                continue;
            double clear = clearShare(fish, middle, place.add(ahead.scale(half)));
            if (clear > clearest)
            {
                best = place;
                clearest = clear;
            }
        }
        return best == null ? null : best.add(0.0, -0.5 * fish.getBbHeight(), 0.0);
    }

    /** Whether nothing is in its way for the next blocks before its snout. */
    static boolean isClearAhead(WildFish fish, double blocks)
    {
        Vec3 middle = fish.position().add(0.0, 0.5 * fish.getBbHeight(), 0.0);
        Vec3 ahead = fish.heading();
        return clearShare(fish, middle.add(ahead.scale(0.5 * fish.bodyLength())), middle.add(ahead.scale(0.5 * fish.bodyLength() + blocks))) >= 1.0;
    }

    /** Whether a long animal can swim there without ploughing through the ground. */
    static boolean isClearWay(WildAnimal animal, Vec3 to)
    {
        return clearShare(animal, animal.position().add(0.0, 0.5 * animal.getBbHeight(), 0.0), to) >= MOSTLY;
    }

    /** Somewhere between surface and ground there, but not so far up or down that the way would be steep. */
    @Nullable
    private static Vec3 atItsDepth(WildFish fish, Vec3 from, Vec3 place)
    {
        Level level = fish.level();
        BlockPos.MutableBlockPos pos = BlockPos.containing(place).mutable();
        if (!isWater(level, pos))
            return null;
        double needed = 0.5 * fish.getBbHeight() + MARGIN;
        int top = pos.getY();
        int bottom = pos.getY();
        double range = STEEPEST * place.subtract(from).horizontalDistance();
        for (; top - place.y < Math.min(range + needed, DEEPEST_LOOK) && isWater(level, pos.setY(top + 1)); top++)
        {
        }
        for (; place.y - bottom < Math.min(range + needed, DEEPEST_LOOK) && isWater(level, pos.setY(bottom - 1)); bottom--)
        {
        }
        double highest = Math.min(top + 1.0 - needed, from.y + range);
        double lowest = Math.max(bottom + needed, from.y - range);
        if (highest < lowest)
            return null;
        double share = fish.getRandom().nextDouble();
        if (fish.biology().swimLevel() == SwimLevel.NEAR_SURFACE)
            share = 1.0 - 0.3 * share;
        return new Vec3(place.x, Mth.lerp(share, lowest, highest), place.z);
    }

    /** How much of a way is water, for the middle of the body, its flanks, its back and its belly. */
    private static double clearShare(WildAnimal animal, Vec3 from, Vec3 to)
    {
        Vec3 way = to.subtract(from);
        double half = 0.45 * animal.getBbHeight();
        double flank = 0.45 * animal.biology().bodyWidth() * animal.lengthInBlocks();
        Vec3 side = new Vec3(-way.z, 0.0, way.x).normalize().scale(flank);
        int steps = Math.max(1, Mth.ceil(way.length() / STEP));
        int clear = 0;
        for (int i = 0; i <= steps; i++)
        {
            Vec3 at = from.add(way.scale((double) i / steps));
            if (isWater(animal, at) && isWater(animal, at.add(side)) && isWater(animal, at.subtract(side)) && isWater(animal, at.add(0.0, half, 0.0)) && isWater(animal, at.add(0.0, -half, 0.0)))
                clear++;
        }
        return (double) clear / (steps + 1);
    }

    private static boolean isWater(WildAnimal animal, Vec3 at)
    {
        return isWater(animal.level(), BlockPos.containing(at));
    }
}

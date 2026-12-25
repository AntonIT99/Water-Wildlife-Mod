package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.platform.Remains;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.List;

/**
 * A dead sperm whale on the bottom of the deep sea: first with its flesh, later only its bones. Nothing but a sight and a place where others
 * feed. It is never saved, since {@link com.wolffsmod.waterwildlife.world.WildlifeSpawner} knows where it lies.
 */
public class WhaleFall extends Remains
{
    /** Half of the part where there is something to eat, in blocks. */
    private static final double HALF_LENGTH = 4.5;
    private static final double BESIDE = 1.3;
    private static final double DRAWN = 128.0;
    private static final int DIRECTIONS = 8;
    /** In degrees. */
    private static final float STEEPEST = 25.0F;
    private static final int HIGHEST_STEP = 5;
    /** What decides between directions that are equally good, in blocks. */
    private static final double CHANCE = 0.5;

    private long number;

    public WhaleFall(EntityType<? extends WhaleFall> type, Level level)
    {
        super(type, level);
        this.noPhysics = true;
        setNoGravity(true);
    }

    /**
     * Lays it where the bottom is most level, along the slope.
     *
     * @param number
     *            of the event it belongs to
     */
    public void lie(BlockPos place, long number, boolean bare)
    {
        this.number = number;
        setBare(bare);
        float best = 0.0F;
        double least = Double.MAX_VALUE;
        for (int i = 0; i < DIRECTIONS; i++)
        {
            float yaw = i * 360.0F / DIRECTIONS;
            double front = ground(place, yaw, HALF_LENGTH);
            double back = ground(place, yaw, -HALF_LENGTH);
            // Across a hollow or a hump is worse than along a slope.
            double uneven = Math.abs(front - back) + 2.0 * Math.abs(front + back) + CHANCE * this.random.nextDouble();
            if (uneven < least)
            {
                least = uneven;
                best = yaw;
            }
        }
        double front = ground(place, best, HALF_LENGTH);
        double back = ground(place, best, -HALF_LENGTH);
        float pitch = (float) Math.toDegrees(Math.atan2(back - front, 2.0 * HALF_LENGTH));
        moveTo(place.getX() + 0.5, place.getY() + Math.max(0.0, (front + back) / 2.0), place.getZ() + 0.5, best, Mth.clamp(pitch, -STEEPEST, STEEPEST));
    }

    /** How much higher the bottom is so far ahead in this direction than at the place. */
    private double ground(BlockPos place, float yaw, double ahead)
    {
        BlockPos.MutableBlockPos pos = BlockPos.containing(Vec3.atCenterOf(place).add(Vec3.directionFromRotation(0.0F, yaw).scale(ahead))).mutable().move(0, HIGHEST_STEP, 0);
        for (int height = HIGHEST_STEP; height > -HIGHEST_STEP; height--)
        {
            if (level().getBlockState(pos.move(0, -1, 0)).isFaceSturdy(level(), pos, Direction.UP))
                return height;
        }
        return -HIGHEST_STEP;
    }

    public long number()
    {
        return this.number;
    }

    /** Somewhere along the body of the whale that lies at this place, or null if it is not there. */
    @Nullable
    public static Vec3 mealAt(Level level, BlockPos place, RandomSource random)
    {
        List<WhaleFall> lying = level.getEntitiesOfClass(WhaleFall.class, new AABB(place).inflate(HIGHEST_STEP));
        if (lying.isEmpty())
            return null;
        WhaleFall whale = lying.get(0);
        Vec3 along = Vec3.directionFromRotation(whale.getXRot(), whale.getYRot()).scale((2.0 * random.nextDouble() - 1.0) * HALF_LENGTH);
        Vec3 aside = Vec3.directionFromRotation(0.0F, whale.getYRot() + (random.nextBoolean() ? 90.0F : -90.0F)).scale(BESIDE * (0.7 + 0.5 * random.nextDouble()));
        return whale.position().add(along).add(aside).add(0.0, 0.2 + 0.8 * random.nextDouble(), 0.0);
    }

    /** Every entity.waterwildlife is a species, for the field guide and the tests. This is none. */
    @Override
    protected Component getTypeName()
    {
        return Component.translatable("event.waterwildlife.whale_fall");
    }

    @Override
    public boolean shouldRenderAtSqrDistance(double distance)
    {
        return distance < DRAWN * DRAWN;
    }
}

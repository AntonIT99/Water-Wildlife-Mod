package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.diving.Divers;
import com.wolffsmod.waterwildlife.entity.Posture;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Lives in a hole in sand, gravel, clay or mud: stands in it with its front part out, facing the current, and
 * withdraws from whoever comes near and for its rest. The hole is no block, so nothing changes in the world.
 */
public class BurrowGoal extends Goal
{
    private static final int SEARCH_INTERVAL = 100;
    private static final int PLACES_TO_TRY = 8;
    private static final int SEARCH_RADIUS = 4;
    private static final int SEARCH_DEPTH = 24;
    /** This far above the ground it digs in right where it is, as after loading the world. */
    private static final double DOWN_HERE = 0.7;
    /** Between two burrows, in blocks. */
    private static final double SPACING = 0.45;
    private static final int LONGEST_WAY = 600;
    /** As a multiple of its cruising speed. Without its burrow it is anyone's prey. */
    private static final double HASTE = 2.5;
    private static final int LOOK_INTERVAL = 10;
    /** As close as any fish lets a player come. */
    private static final double PLAYER_DISTANCE = 1.8;
    /** Many eyes see more, so a colony is much shyer than one that lives alone. */
    private static final double PLAYER_DISTANCE_OF_COLONY = 3.5;
    /** Whoever sneaks comes this much closer. */
    private static final double SNEAKING = 0.45;
    private static final int SHORTEST_HIDING = 60;
    private static final int LONGEST_HIDING = 160;
    /** How long the current takes to turn once around, in ticks. All of a colony face it. */
    private static final int TIDE = 48000;
    private static final float TURN = 4.0F;

    private final WildFish fish;
    private int untilSearch;
    private int untilLook;
    private int ticksOnWay;
    private int hiding;
    /** Where it comes out of the ground. */
    @Nullable
    private Vec3 burrow;

    public BurrowGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (!this.fish.isInWater() || this.untilSearch-- > 0)
            return false;
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL);
        this.burrow = findBurrow();
        return this.burrow != null;
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.burrow != null && this.fish.isInWater();
    }

    @Override
    public void start()
    {
        this.ticksOnWay = 0;
        this.untilLook = 0;
        // Soon again, should something chase it off.
        this.untilSearch = 0;
    }

    @Override
    public void stop()
    {
        this.burrow = null;
        this.fish.setPosture(Posture.FREE);
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        if (this.fish.posture().isInBurrow())
            dwell();
        else
            swimThere();
    }

    // ---- on the way

    private void swimThere()
    {
        double distance = this.burrow.distanceTo(this.fish.position());
        if (distance < Math.max(0.3, 0.6 * this.fish.lengthInBlocks()))
        {
            if (isFree(this.burrow))
                moveIn();
            else
                this.burrow = null;
            return;
        }
        if (this.ticksOnWay++ > reducedTickDelay(LONGEST_WAY))
        {
            this.burrow = null;
            this.untilSearch = reducedTickDelay(SEARCH_INTERVAL);
        }
        else if (distance < 1.5)
            this.fish.getMoveControl().setWantedPosition(this.burrow.x, this.burrow.y, this.burrow.z, HASTE);
        else if (this.fish.getNavigation().isDone())
            this.fish.getNavigation().moveTo(this.burrow.x, this.burrow.y + 0.05, this.burrow.z, HASTE);
    }

    private void moveIn()
    {
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
        this.fish.setPos(this.burrow);
        this.fish.setXRot(0.0F);
        this.fish.setPosture(Posture.PEERING);
    }

    // ---- at home

    private void dwell()
    {
        faceTheCurrent();
        if (this.untilLook-- > 0)
            return;
        this.untilLook = reducedTickDelay(LOOK_INTERVAL);
        // Someone may have dug its ground away.
        if (!isGround(BlockPos.containing(this.burrow)))
        {
            this.burrow = null;
            return;
        }
        if (isInDanger() || this.fish.biology().activity().isResting(this.fish.level()))
        {
            this.hiding = this.fish.getRandom().nextIntBetweenInclusive(SHORTEST_HIDING, LONGEST_HIDING) / LOOK_INTERVAL;
            this.fish.setPosture(Posture.HIDDEN);
        }
        else if (this.fish.isHidden() && this.hiding-- <= 0)
            this.fish.setPosture(Posture.PEERING);
    }

    private boolean isInDanger()
    {
        if (this.fish.threat() != null)
            return true;
        double distance = this.fish.isSolitary() ? PLAYER_DISTANCE : PLAYER_DISTANCE_OF_COLONY;
        Tank tank = this.fish.tank();
        Player player = tank == null ? Divers.tooClose(this.fish, distance) : nearestTo(distance);
        if (player == null)
            return false;
        // In a tank it has got used to those outside.
        if (tank != null && !tank.contains(player.blockPosition()) && !tank.contains(BlockPos.containing(player.getEyePosition())))
            return false;
        // The first to see someone warns its neighbours.
        if (!this.fish.isHidden())
            this.fish.startle(player.position());
        return true;
    }

    /** One in a tank minds neither speed nor bubbles. */
    @Nullable
    private Player nearestTo(double distance)
    {
        Player player = this.fish.level().getNearestPlayer(this.fish.getX(), this.fish.getY(), this.fish.getZ(), distance, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        return player != null && player.isShiftKeyDown() && player.distanceToSqr(this.fish) > Mth.square(SNEAKING * distance) ? null : player;
    }

    private void faceTheCurrent()
    {
        float current = 360.0F * (this.fish.level().getGameTime() % TIDE) / TIDE;
        this.fish.setYRot(Mth.approachDegrees(this.fish.getYRot(), current, TURN));
        this.fish.yBodyRot = this.fish.getYRot();
        this.fish.yHeadRot = this.fish.getYRot();
    }

    // ---- the ground

    @Nullable
    private Vec3 findBurrow()
    {
        BlockPos here = this.fish.blockPosition();
        if (this.fish.getY() - here.getY() < DOWN_HERE && isGround(here))
        {
            Vec3 place = new Vec3(this.fish.getX(), here.getY(), this.fish.getZ());
            if (isFree(place))
                return place;
        }
        RandomSource random = this.fish.getRandom();
        Tank tank = this.fish.tank();
        for (int i = 0; i < PLACES_TO_TRY; i++)
        {
            // From near to far, or the eels of a colony would scatter.
            int radius = 1 + i * SEARCH_RADIUS / PLACES_TO_TRY;
            BlockPos.MutableBlockPos pos = here.offset(random.nextIntBetweenInclusive(-radius, radius), random.nextInt(3), random.nextIntBetweenInclusive(-radius, radius)).mutable();
            for (int depth = 0; depth < SEARCH_DEPTH && isWater(pos) && isWater(pos.below()); depth++)
                pos.move(0, -1, 0);
            Vec3 place = new Vec3(pos.getX() + 0.2 + 0.6 * random.nextDouble(), pos.getY(), pos.getZ() + 0.2 + 0.6 * random.nextDouble());
            // Not in the next tank, behind the glass.
            if (isGround(pos) && isFree(place) && (tank == null || tank.contains(pos)))
                return place;
        }
        return null;
    }

    /** Whether there is water here, and ground below that can be dug in. */
    private boolean isGround(BlockPos pos)
    {
        BlockState below = this.fish.level().getBlockState(pos.below());
        return isWater(pos) && this.fish.level().getBlockState(pos).getCollisionShape(this.fish.level(), pos).isEmpty()
            && (below.is(BlockTags.SAND) || below.is(BlockTags.DIRT) || below.is(Blocks.GRAVEL) || below.is(Blocks.CLAY)) && below.isCollisionShapeFullBlock(this.fish.level(), pos.below());
    }

    private boolean isFree(Vec3 place)
    {
        AABB around = AABB.ofSize(place, 2.0 * SPACING, 1.0, 2.0 * SPACING);
        return this.fish.level().getEntitiesOfClass(WildFish.class, around, other -> other != this.fish && other.posture().isInBurrow()).isEmpty();
    }

    private boolean isWater(BlockPos pos)
    {
        return this.fish.level().getFluidState(pos).is(FluidTags.WATER);
    }
}

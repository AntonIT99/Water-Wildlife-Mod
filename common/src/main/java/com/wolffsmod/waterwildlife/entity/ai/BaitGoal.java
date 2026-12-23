package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.fishing.Bait;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Comes to look at an angler's bait, keeps a little off it, and takes it when its turn has come. A fish
 * that lies in wait for its prey does the same here: it hangs still before the bait, then shoots at it.
 */
public class BaitGoal extends Goal
{
    private static final double AIM = Math.cos(20.0 * Mth.DEG_TO_RAD);
    private static final float TURN = 6.0F;
    private static final int LOOK_BEFORE_STRIKE = 25;
    private static final int LONGEST_STRIKE = 16;

    private final WildFish fish;
    private Vec3 place = Vec3.ZERO;
    private int untilNewPlace;
    private int aimed;
    private int strikeTicks;

    public BaitGoal(WildFish fish)
    {
        this.fish = fish;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        return this.fish.bait() != null && this.fish.isInWater();
    }

    @Override
    public boolean requiresUpdateEveryTick()
    {
        return true;
    }

    @Override
    public void start()
    {
        this.untilNewPlace = 0;
        this.aimed = 0;
        this.strikeTicks = 0;
        this.fish.getNavigation().stop();
    }

    @Override
    public void stop()
    {
        this.fish.setMouthOpen(false);
        this.fish.getNavigation().stop();
        ((FishMoveControl) this.fish.getMoveControl()).stop();
    }

    @Override
    public void tick()
    {
        Bait bait = this.fish.bait();
        if (bait == null || this.fish.isCaught())
            return;
        if (!bait.isBiter(this.fish))
            hover(bait.position());
        else if (this.fish.biology().swimStyle() == SwimStyle.LURKING)
            strike(bait);
        else
            nibble(bait);
    }

    private void hover(Vec3 bait)
    {
        double length = this.fish.lengthInBlocks();
        if (this.untilNewPlace-- <= 0)
        {
            var random = this.fish.getRandom();
            this.untilNewPlace = random.nextIntBetweenInclusive(40, 120);
            double angle = random.nextDouble() * Mth.TWO_PI;
            double away = 0.4 + 0.7 * random.nextDouble() + 0.7 * length;
            this.place = new Vec3(Math.cos(angle) * away, -0.15 - 0.7 * random.nextDouble(), Math.sin(angle) * away);
        }
        Vec3 target = bait.add(this.place);
        if (!this.fish.level().getFluidState(BlockPos.containing(target)).is(FluidTags.WATER))
            target = bait.add(0.0, -0.3, 0.0);
        double distance = target.distanceTo(this.fish.position());
        if (distance > 0.1 + 0.5 * length)
            swimTo(target, distance);
        else
            turnTo(bait);
    }

    /** Fast from afar and slow at the end, as something that cannot make up its mind. */
    private void swimTo(Vec3 target, double distance)
    {
        double speed = Mth.clamp(0.8 + 1.2 * distance, 0.8, this.fish.burst() * 0.5);
        if (this.fish.horizontalCollision && distance > 1.0)
            this.fish.getNavigation().moveTo(target.x, target.y, target.z, speed);
        else if (this.fish.getNavigation().isDone())
            this.fish.getMoveControl().setWantedPosition(target.x, target.y, target.z, speed);
    }

    private void nibble(Bait bait)
    {
        Vec3 target = bait.position();
        if (reaches(target))
        {
            bait.take(this.fish);
            return;
        }
        double distance = target.distanceTo(this.fish.mouth());
        if (distance > 1.0 + this.fish.lengthInBlocks())
            swimTo(target, distance);
        else
            snatch(target, this.fish.burst() * 0.4);
    }

    private void strike(Bait bait)
    {
        Vec3 target = bait.position();
        Vec3 way = target.subtract(this.fish.mouth());
        if (this.strikeTicks > 0)
        {
            if (reaches(target))
                bait.take(this.fish);
            else if (--this.strikeTicks == 0)
                this.fish.setMouthOpen(false);
            else
                snatch(target, this.fish.burst());
            return;
        }
        if (way.length() > 1.3 * this.fish.lengthInBlocks())
        {
            this.aimed = 0;
            swimTo(target, 1.0 + way.length());
            return;
        }
        ((FishMoveControl) this.fish.getMoveControl()).stop();
        turnTo(target);
        Vec3 level = way.multiply(1.0, 0.0, 1.0);
        Vec3 heading = this.fish.heading().multiply(1.0, 0.0, 1.0);
        // Right under the bait there is no direction left to aim in.
        boolean aims = level.length() < 0.2 * this.fish.lengthInBlocks() || level.normalize().dot(heading.normalize()) > AIM;
        if (aims && ++this.aimed > LOOK_BEFORE_STRIKE)
        {
            this.aimed = 0;
            this.strikeTicks = LONGEST_STRIKE;
            this.fish.setMouthOpen(true);
            this.fish.dash(way);
        }
    }

    /** Aims beyond the bait, because a fish counts as arrived when its middle is near, not its mouth. */
    private void snatch(Vec3 target, double speed)
    {
        Vec3 from = this.fish.position();
        Vec3 way = target.subtract(from);
        Vec3 beyond = target.add(way.normalize().scale(0.5 * this.fish.lengthInBlocks()));
        this.fish.getNavigation().stop();
        this.fish.getMoveControl().setWantedPosition(beyond.x, target.y - this.fish.biology().mouthHeight() * this.fish.lengthInBlocks(), beyond.z, speed);
    }

    private boolean reaches(Vec3 target)
    {
        return this.fish.mouth().distanceTo(target) < 0.08 + 0.2 * this.fish.lengthInBlocks();
    }

    private void turnTo(Vec3 target)
    {
        double x = target.x - this.fish.getX();
        double z = target.z - this.fish.getZ();
        if (x * x + z * z < 0.01)
            return;
        float direction = (float) (Mth.atan2(z, x) * Mth.RAD_TO_DEG) - 90.0F;
        this.fish.setYRot(Mth.approachDegrees(this.fish.getYRot(), direction, TURN));
        this.fish.yBodyRot = this.fish.getYRot();
        this.fish.yHeadRot = this.fish.getYRot();
    }
}

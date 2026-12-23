package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bull shark, Bullenhai, requin-bouledogue. Swims from the sea far up rivers. */
public class BullShark extends WildFish
{
    public BullShark(EntityType<? extends BullShark> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BULL_SHARK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bull_shark.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Broadnosed pipefish, Grasnadel, siphonostome. A blade of seagrass with a snout as deep as its body. */
public class BroadnosedPipefish extends WildFish
{
    public BroadnosedPipefish(EntityType<? extends BroadnosedPipefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BROADNOSED_PIPEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.broadnosed_pipefish.";
    }
}

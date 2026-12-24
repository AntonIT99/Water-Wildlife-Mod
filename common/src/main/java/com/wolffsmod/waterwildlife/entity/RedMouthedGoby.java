package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red-mouthed goby, Rotmaulgrundel, gobie à bouche rouge. A goby that looks as if it had bitten its lips. */
public class RedMouthedGoby extends WildFish
{
    public RedMouthedGoby(EntityType<? extends RedMouthedGoby> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_MOUTHED_GOBY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_mouthed_goby.";
    }
}

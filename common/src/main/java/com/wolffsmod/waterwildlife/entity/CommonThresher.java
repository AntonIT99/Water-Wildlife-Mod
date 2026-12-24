package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common thresher, Fuchshai, requin-renard commun. Half of it is tail, and it hits with that. */
public class CommonThresher extends WildFish
{
    public CommonThresher(EntityType<? extends CommonThresher> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_THRESHER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_thresher.";
    }
}

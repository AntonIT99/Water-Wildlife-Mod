package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common rudd, Rotfeder, rotengle. Red-finned shoals under the surface of weedy lakes. */
public class CommonRudd extends WildFish
{
    public CommonRudd(EntityType<? extends CommonRudd> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_RUDD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_rudd.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common bream, Brachse, brème commune. Its shoals dig in the ground of lakes and slow rivers. */
public class CommonBream extends WildFish
{
    public CommonBream(EntityType<? extends CommonBream> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_BREAM;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_bream.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common nase, Nase, hotu. Scrapes algae from stones with a horny lower lip. */
public class CommonNase extends WildFish
{
    public CommonNase(EntityType<? extends CommonNase> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_NASE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_nase.";
    }
}

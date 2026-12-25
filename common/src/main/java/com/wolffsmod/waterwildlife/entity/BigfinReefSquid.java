package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bigfin reef squid, Großflossen-Riffkalmar, calmar tonnelet. Hovers over the reef and talks in colours. */
public class BigfinReefSquid extends WildFish
{
    public BigfinReefSquid(EntityType<? extends BigfinReefSquid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BIGFIN_REEF_SQUID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bigfin_reef_squid.";
    }
}

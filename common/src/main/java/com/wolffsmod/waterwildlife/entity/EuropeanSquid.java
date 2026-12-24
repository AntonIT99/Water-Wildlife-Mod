package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European squid, Gemeiner Kalmar, encornet. Shoals in open water and leaves nothing but ink where it was. */
public class EuropeanSquid extends WildFish
{
    public EuropeanSquid(EntityType<? extends EuropeanSquid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_SQUID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_squid.";
    }
}

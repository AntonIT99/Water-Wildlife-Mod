package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Humboldt squid, Humboldt-Kalmar, calmar de Humboldt. Rises in shoals at night to hunt lanternfish. */
public class HumboldtSquid extends WildFish
{
    public HumboldtSquid(EntityType<? extends HumboldtSquid> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HUMBOLDT_SQUID;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.humboldt_squid.";
    }
}

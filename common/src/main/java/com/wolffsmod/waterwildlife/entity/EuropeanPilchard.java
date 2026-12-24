package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** European pilchard, Sardine, sardine. The sardine of the tins, in dense silver shoals. */
public class EuropeanPilchard extends WildFish
{
    public EuropeanPilchard(EntityType<? extends EuropeanPilchard> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EUROPEAN_PILCHARD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.european_pilchard.";
    }
}

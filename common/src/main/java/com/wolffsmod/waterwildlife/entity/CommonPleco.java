package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Common pleco, Gemeiner Saugwels, pléco commun. The armoured algae eater of aquariums. */
public class CommonPleco extends WildFish
{
    public CommonPleco(EntityType<? extends CommonPleco> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.COMMON_PLECO;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.common_pleco.";
    }
}

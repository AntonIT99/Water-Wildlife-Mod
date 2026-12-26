package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Argentine Hake, Argentinischer Seehecht, Merlu d'Argentine. */
public class ArgentineHake extends WildFish
{
    public ArgentineHake(EntityType<? extends ArgentineHake> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ARGENTINE_HAKE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.argentine_hake.";
    }
}

package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Iporanga blind catfish, Iporanga-Blindwels, poisson-chat aveugle d'Iporanga. Explores the cave streams of southern Brazil. */
public class IporangaBlindCatfish extends WildFish
{
    public IporangaBlindCatfish(EntityType<? extends IporangaBlindCatfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.IPORANGA_BLIND_CATFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.iporanga_blind_catfish.";
    }
}

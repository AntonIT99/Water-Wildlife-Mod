package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Congo blind barb, Kongo-Blindbarbe, barbu aveugle du Congo. Of a few caves near Mbanza-Ngungu. */
public class CongoBlindBarb extends WildFish
{
    public CongoBlindBarb(EntityType<? extends CongoBlindBarb> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CONGO_BLIND_BARB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.congo_blind_barb.";
    }
}

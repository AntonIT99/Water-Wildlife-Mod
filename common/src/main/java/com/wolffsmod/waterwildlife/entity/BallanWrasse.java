package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ballan wrasse, Gefleckter Lippfisch, vieille commune. Thick-lipped, marbled green to red. */
public class BallanWrasse extends WildFish
{
    public BallanWrasse(EntityType<? extends BallanWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BALLAN_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ballan_wrasse.";
    }
}

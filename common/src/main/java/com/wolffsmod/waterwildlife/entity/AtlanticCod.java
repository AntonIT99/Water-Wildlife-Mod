package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic cod, Atlantischer Kabeljau, morue de l'Atlantique. The real one, with barbel and white lateral line. */
public class AtlanticCod extends WildFish
{
    public AtlanticCod(EntityType<? extends AtlanticCod> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_COD;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_cod.";
    }
}

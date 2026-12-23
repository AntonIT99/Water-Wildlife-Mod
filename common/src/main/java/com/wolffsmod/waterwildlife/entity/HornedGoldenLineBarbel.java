package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Horned golden-line barbel, Nashorn-Goldlinienbarbe, barbeau cavernicole à corne. Wears a horn on its nape. */
public class HornedGoldenLineBarbel extends WildFish
{
    public HornedGoldenLineBarbel(EntityType<? extends HornedGoldenLineBarbel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.HORNED_GOLDEN_LINE_BARBEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.horned_golden_line_barbel.";
    }
}
